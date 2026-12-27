"""Trained files are recognised from their contents, and load by path."""

import argparse
import json
import re
import subprocess
import sys
import types
from importlib.resources import files

import pytest

torch = pytest.importorskip("torch")

import odii
from odii import cli
from odii.eval.compare import parse_model, parse_models
from odii.models.identify import dfine_input_size, identify
from odii.pipeline import _resolve_names, load_coco_names, parse_names


def _save(path, shapes, **more):
    state = {name: torch.zeros(shape) for name, shape in shapes.items()}
    torch.save({"model": state, **more}, path)
    return path


def _yolox(classes, width=32, blocks=3):
    return {
        "backbone.backbone.stem.conv.conv.weight": (width, 1),
        "head.cls_preds.0.weight": (classes, 1),
        **{f"backbone.backbone.dark3.1.m.{i}.conv1.conv.weight": (1,) for i in range(blocks)},
    }


def _dfine(classes, anchors=8400, stem=16, d_model=256):
    return {
        "backbone.stem.stem4.conv.weight": (stem, 1),
        "decoder.dec_score_head.0.weight": (classes, d_model),
        "decoder.anchors": (1, anchors, 4),
    }


def _rfdetr(rows, layers=3, side=32):
    return {
        "backbone.0.encoder.encoder.embeddings.position_embeddings": (1, side * side + 1, 384),
        "class_embed.weight": (rows, 256),
        **{f"transformer.decoder.layers.{i}.linear1.weight": (1,) for i in range(layers)},
    }


# -- what a file is ---------------------------------------------------------------------------


@pytest.mark.parametrize("width,blocks,model", [
    (32, 3, "yolox-s"), (48, 6, "yolox-m"), (64, 9, "yolox-l"), (80, 12, "yolox-x"),
])
def test_yolox_sizes(tmp_path, width, blocks, model):
    info = identify(_save(tmp_path / "a.pth", _yolox(3, width, blocks)))
    assert (info.model, info.num_classes, info.needs) == (model, 3, ["names"])


def test_custom_yolox_size_needs_its_experiment(tmp_path):
    path = _save(tmp_path / "tiny.pth", _yolox(80, width=24))
    info = identify(path)
    assert info.needs == ["exp"] and info.class_names == load_coco_names()
    with pytest.raises(ValueError, match="--exp"):
        info.loadable_name()
    assert identify(path, exp="my_exp.py").loadable_name() == "yolox-s"


@pytest.mark.parametrize("anchors,stem,d_model,model,size", [
    (2000, 16, 128, "dfine-n", 640), (8400, 16, 256, "dfine-s", 640),
    (5376, 32, 256, "dfine-m", 512), (21504, 64, 256, "dfine-x", 1024),
    (8401, 48, 256, "dfine-l", None),
])
def test_dfine_size_and_resolution(tmp_path, anchors, stem, d_model, model, size):
    info = identify(_save(tmp_path / "a.pth", _dfine(2, anchors, stem, d_model)))
    assert (info.model, info.input_size) == (model, size)


def test_dfine_input_size_of_every_multiple_of_32():
    for size in range(32, 1600, 32):
        assert dfine_input_size(sum((size // s) ** 2 for s in (8, 16, 32)), 3) == size
        assert dfine_input_size(sum((size // s) ** 2 for s in (16, 32)), 2) == size


@pytest.mark.parametrize("layers,side,model", [
    (2, 24, "rfdetr-n"), (3, 32, "rfdetr-s"), (4, 36, "rfdetr-m"), (4, 44, "rfdetr-l"),
    (4, 40, "rfdetr-m"),  # another resolution: m and l are the same network
])
def test_rfdetr_sizes_and_names(tmp_path, layers, side, model):
    path = _save(tmp_path / "a.pth", _rfdetr(4, layers, side), args={"class_names": ["a", "b", "c"]})
    info = identify(path)
    assert (info.model, info.input_size) == (model, side * 16)
    assert info.class_names == ["a", "b", "c"] and not info.needs


def test_unsupported_rfdetr_files_say_so(tmp_path):
    assert "size ODII doesn't have" in identify(_save(tmp_path / "a.pth", _rfdetr(4, 5))).problem
    seg = {**_rfdetr(4), "segmentation_head.x": (1,)}
    assert "segmentation" in identify(_save(tmp_path / "b.pth", seg)).problem


def test_yolov7_and_yolov9(tmp_path):
    v7, v9 = tmp_path / "v7.pt", tmp_path / "v9.pt"
    torch.save({"105.heads.0.head_conv.weight": torch.zeros(24, 1)}, v7)
    torch.save({"22.heads.0.class_conv.2.weight": torch.zeros(3, 1),
                "0.conv.weight": torch.zeros(32, 1)}, v9)
    assert (identify(v7).model, identify(v7).num_classes) == ("yolov7", 3)
    assert (identify(v9).model, identify(v9).num_classes) == ("yolov9-s", 3)


def _frcnn(rows, backbone="r50"):
    """The shapes identify reads from a torchvision Faster R-CNN state dict."""
    head = {"r50": "fc6", "r50v2": "0.0", "mobilenet": "fc6"}[backbone]
    body = (
        {"backbone.body.16.0.weight": (960, 160, 1, 1)} if backbone == "mobilenet" else
        {"backbone.body.layer1.0.conv3.weight": (1,), "backbone.body.layer3.5.conv3.weight": (1,)}
    )
    return {
        **body,
        f"roi_heads.box_head.{head}.weight": (1,),
        "roi_heads.box_predictor.cls_score.weight": (rows, 1),
        "rpn.head.cls_logits.weight": (15 if backbone == "mobilenet" else 3, 1),
    }


@pytest.mark.parametrize("backbone,filename,model,size,title", [
    ("r50", "a.pth", "fasterrcnn-r50", 800, "Faster R-CNN R50"),
    ("r50v2", "a.pth", "fasterrcnn-r50v2", 800, "Faster R-CNN R50 v2"),
    ("mobilenet", "a.pth", "fasterrcnn-mobilenet", 800, "Faster R-CNN MobileNet"),
    ("mobilenet", "epoch_320.pth", "fasterrcnn-mobilenet", 800, "Faster R-CNN MobileNet"),
    ("mobilenet", "mobilenet_v3_large_320_fpn.pth", "fasterrcnn-mobilenet-320", 320,
     "Faster R-CNN MobileNet 320"),
    ("mobilenet", "my-MobileNet-320.pth", "fasterrcnn-mobilenet-320", 320,
     "Faster R-CNN MobileNet 320"),
])
def test_faster_rcnn_variants(tmp_path, backbone, filename, model, size, title):
    info = identify(_save(tmp_path / filename, _frcnn(4, backbone)))
    assert (info.model, info.input_size, info.title) == (model, size, title)
    assert (info.num_classes, info.needs) == (3, ["names"])


def test_faster_rcnn_coco_head_and_training_args(tmp_path):
    args = argparse.Namespace(model="fasterrcnn_mobilenet_v3_large_320_fpn")
    info = identify(_save(tmp_path / "a.pth", _frcnn(91, "mobilenet"), args=args))
    assert (info.model, info.num_classes) == ("fasterrcnn-mobilenet-320", 80)
    assert info.class_names == load_coco_names() and not info.needs
    args.model = "fasterrcnn_mobilenet_v3_large_fpn"
    info = identify(_save(tmp_path / "mobilenet_320.pth", _frcnn(91, "mobilenet"), args=args))
    assert info.model == "fasterrcnn-mobilenet"


def test_faster_rcnn_under_other_keys(tmp_path):
    path = tmp_path / "a.pth"
    state = {f"module.{k}": torch.zeros(v) for k, v in _frcnn(4).items()}
    torch.save({"model_state_dict": state}, path)
    assert identify(path).model == "fasterrcnn-r50"


@pytest.mark.parametrize("extra,message", [
    ({"roi_heads.mask_head.0.0.weight": (1,)}, "Mask R-CNN"),
    ({"roi_heads.keypoint_head.0.weight": (1,)}, "Keypoint R-CNN"),
    ({"rpn.head.cls_logits.weight": (9, 1)}, "Custom anchors"),
])
def test_unsupported_faster_rcnn_files_say_so(tmp_path, extra, message):
    info = identify(_save(tmp_path / "a.pth", {**_frcnn(91), **extra}))
    assert info.model is None and message in info.problem


@pytest.mark.parametrize("key,message", [
    ("head.classification_head.cls_logits.weight", "RetinaNet"),
    ("head.classification_head.module_list.0.weight", "SSD"),
    ("head.regression_head.bbox_ctrness.weight", "FCOS"),
])
def test_other_torchvision_detectors_are_named(tmp_path, key, message):
    shapes = {key: (1,), "head.classification_head.conv.weight": (1,)}
    info = identify(_save(tmp_path / "a.pth", shapes))
    assert info.model is None and f"is a {message} model" in info.problem


def test_whole_torchvision_model_asks_for_the_state_dict(tmp_path):
    faster_rcnn = pytest.importorskip("torchvision.models.detection.faster_rcnn")
    path = tmp_path / "a.pth"
    torch.save({"model": faster_rcnn.FastRCNNPredictor(1, 2)}, path)
    assert "model.state_dict()" in identify(path).problem


@pytest.mark.parametrize("module,message", [
    ("ultralytics.nn.tasks", "yolo export"), ("models.yolo", "export.py"),
])
def test_other_projects_get_export_advice(tmp_path, monkeypatch, module, message):
    parts = module.split(".")
    for i in range(1, len(parts) + 1):
        monkeypatch.setitem(sys.modules, ".".join(parts[:i]), types.ModuleType(".".join(parts[:i])))
    network = type("Network", (), {"__module__": module})
    sys.modules[module].Network = network
    path = tmp_path / "best.pt"
    torch.save({"model": network()}, path)
    monkeypatch.undo()
    assert message in identify(path).problem
    with pytest.raises(ValueError, match=re.escape(message)):
        odii.load(path)


@pytest.mark.parametrize("content", [b"", b"not a checkpoint", b"PK\x03\x04broken"])
def test_damaged_files_are_reported(tmp_path, content):
    path = tmp_path / "bad.pt"
    path.write_bytes(content)
    assert "damaged" in identify(path).problem


def test_the_old_file_format_is_read(tmp_path):
    path = tmp_path / "old.pth"
    state = {k: torch.zeros(v) for k, v in _yolox(5).items()}
    torch.save({"model": state}, path, _use_new_zipfile_serialization=False)
    assert identify(path).num_classes == 5


class _Evil:
    def __init__(self, target):
        self.target = target

    def __reduce__(self):
        return (open, (self.target, "w"))


def test_reading_a_file_never_runs_its_code(tmp_path):
    marker = tmp_path / "it-ran"
    path = tmp_path / "evil.pth"
    torch.save({"model": {k: torch.zeros(v) for k, v in _yolox(3).items()},
                "extra": _Evil(str(marker))}, path)
    assert identify(path).model == "yolox-s"
    assert not marker.exists()


@pytest.mark.parametrize("shapes,model", [
    (_dfine(2), "dfine-s"), (_frcnn(4), "fasterrcnn-r50"),
])
def test_identify_needs_no_torch(tmp_path, shapes, model):
    path = _save(tmp_path / "a.pth", shapes)
    code = ("import sys; from odii.models.identify import identify; "
            f"assert identify({str(path)!r}).model == {model!r}; "
            "sys.exit(int('torch' in sys.modules or 'transformers' in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def _folder(path, labels, variant="dfine-s"):
    path.mkdir()
    doc = json.loads(files("odii").joinpath(f"data/detr/{variant}.json").read_text())
    doc["id2label"] = {str(i): n for i, n in enumerate(labels)}
    (path / "config.json").write_text(json.dumps(doc))
    (path / "model.safetensors").write_bytes(b"")
    return path


@pytest.mark.parametrize("labels,names,needs", [
    (["squirrel"], ["squirrel"], []), (["class_0"], None, ["names"]),
    (["LABEL_0", "LABEL_1"], None, ["names"]),
])
def test_folders(tmp_path, labels, names, needs):
    info = identify(_folder(tmp_path / "m", labels))
    assert (info.model, info.class_names, info.needs) == ("dfine-s", names, needs)


def test_folder_of_another_model(tmp_path):
    folder = _folder(tmp_path / "m", ["a"])
    (folder / "config.json").write_text('{"model_type": "yolos"}')
    assert "yolos" in identify(folder).problem


@pytest.mark.parametrize("name,size", [("yolov3", 416), ("yolov4", 608)])
def test_darknet_files_need_their_cfg(tmp_path, name, size):
    weights, cfg = tmp_path / "my.weights", tmp_path / "my.cfg"
    weights.write_bytes(b"x")
    text = files("odii").joinpath(f"data/cfg/{name}.cfg").read_text()
    cfg.write_text(re.sub(r"classes\s*=\s*80", "classes=3", text))
    info = identify(weights)
    assert info.needs == ["config", "names"] and info.choices == ["yolov4", "yolov3"]
    with pytest.raises(ValueError, match="--config"):
        odii.load(weights)
    info = identify(weights, config=cfg)
    assert (info.model, info.num_classes, info.input_size) == (name, 3, size)


# -- loading ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def custom_yolox(tmp_path_factory):
    """A yolox-s file with 3 classes, as training with a changed class count leaves it."""
    from odii.models.yolox import load_exp_file

    exp = load_exp_file(files("odii").joinpath("data/yolox_exps/yolox_s.py"))
    exp.num_classes = 3
    path = tmp_path_factory.mktemp("yolox") / "best.pth"
    torch.save({"model": exp.get_model().state_dict()}, path)
    return path


def test_checkpoint_loads_by_path_without_an_experiment(custom_yolox):
    det = odii.load(custom_yolox, class_names=["a", "b", "c"], device="cpu", size=320)
    assert det.class_names == ["a", "b", "c"] and det.post.num_classes == 3
    assert det.pre.size == (320, 320)
    with pytest.warns(UserWarning, match="class_0"):
        assert len(odii.load("yolox-s", weights=custom_yolox, device="cpu").class_names) == 3
    with pytest.raises(ValueError, match="num_classes=3"):
        odii.load(custom_yolox, class_names=["a"])
    with pytest.raises(ValueError, match="does fit yolox-s"):
        odii.load("yolox-m", weights=custom_yolox)


def test_experiment_may_import_yolox_late_and_sets_the_size(tmp_path):
    """Upstream's yolox_nano.py imports yolox.models inside get_model."""
    exp = tmp_path / "nano.py"
    exp.write_text(
        "from yolox.exp import Exp as MyExp\n"
        "class Exp(MyExp):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.depth, self.width, self.num_classes = 0.33, 0.25, 2\n"
        "        self.test_size = (416, 416)\n"
        "    def get_model(self):\n"
        "        from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead\n"
        "        ch = [256, 512, 1024]\n"
        "        return YOLOX(YOLOPAFPN(0.33, 0.25, in_channels=ch, depthwise=True),\n"
        "                     YOLOXHead(2, 0.25, in_channels=ch, depthwise=True))\n")
    from odii.models.yolox import _VENDOR, load_exp_file
    from odii.weights import module_aliases

    with module_aliases({"yolox": _VENDOR}):
        state = load_exp_file(exp).get_model().state_dict()
    path = tmp_path / "nano.pth"
    torch.save({"model": state}, path)
    det = odii.load(path, exp=exp, class_names=["a", "b"], device="cpu")
    assert det.pre.size == (416, 416)
    assert "yolox" not in sys.modules


def test_yolov3_uses_the_size_in_a_custom_cfg(tmp_path, monkeypatch):
    from odii.models import yolov3

    seen = {}
    monkeypatch.setattr(yolov3, "build_darknet",
                        lambda name, pre_for, **kw: seen.setdefault("size", pre_for(608, 608).size))
    yolov3.build(weights="w", config="my.cfg")
    assert seen.pop("size") == 608
    yolov3.build(weights="w", config="my.cfg", size=320)
    assert seen.pop("size") == 320
    yolov3.build(weights="w")
    assert seen.pop("size") == 416


@pytest.mark.parametrize("name", ["nope.pth", "nope.onnx", "nope.weights"])
def test_missing_file_is_not_an_unknown_model(name):
    with pytest.raises(FileNotFoundError, match=name):
        odii.load(name)


# -- class names ------------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["names: [cat, dog]", "names:\n  1: dog\n  0: cat\nnc: 2"])
def test_names_from_data_yaml(tmp_path, text):
    path = tmp_path / "data.yaml"
    path.write_text(text)
    assert _resolve_names(path) == ["cat", "dog"]


@pytest.mark.parametrize("text", ["nc: 2", "names: 3", "- a", "a: [", "names: {x: a}"])
def test_data_yaml_without_names(tmp_path, text):
    path = tmp_path / "data.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match="no `names` list"):
        _resolve_names(path)


@pytest.mark.parametrize("text,expected", [
    ("cat, dog,,bird ", ["cat", "dog", "bird"]), ("red squirrel", ["red squirrel"]),
    ("a\nb\n", ["a", "b"]), ("classes.txt", "classes.txt"), ("my/names", "my/names"),
    (None, None), (" , ", None),
])
def test_typed_names(text, expected):
    assert parse_names(text) == expected


# -- command line -----------------------------------------------------------------------------


def test_cli_predicts_from_a_path(custom_yolox, tmp_path, capsys):
    import numpy as np
    from PIL import Image

    image = tmp_path / "a.png"
    Image.fromarray(np.zeros((40, 60, 3), np.uint8)).save(image)
    args = ["predict", str(custom_yolox), str(image), "--device", "cpu", "--size", "64", "--json"]
    assert cli.main([*args, "--names", "a,b,c", "--conf", "0"]) == 0
    assert set(json.loads(capsys.readouterr().out)["class_names"]) <= {"a", "b", "c"}
    assert cli.main([*args, "--names", "a,b"]) == 2
    assert "2 entries" in capsys.readouterr().err


def test_size_reaches_every_command(monkeypatch):
    parser = cli.build_parser()
    for command in (["predict", "m", "i"], ["export", "m", "--out", "o"], ["serve", "m"],
                    ["bench", "m"], ["eval", "m", "d"], ["track", "m", "s"], ["ui", "m"]):
        args = parser.parse_args([*command, "--size", "512", "--names", "a,b"])
        assert args.size == 512 and args.names == ["a", "b"], command
    seen = {}
    monkeypatch.setattr(odii, "load", lambda name, **kw: seen.update(kw))
    cli._load("m", weights=None, config=None, exp=None, names=["a"], device="cpu", size=512)
    assert seen == {"weights": None, "device": "cpu", "class_names": ["a"], "size": 512}


def test_compare_options_and_labels(tmp_path, custom_yolox):
    path = str(custom_yolox)
    spec = parse_model(f"{path},names=a,b,c,size=512")
    assert (spec.label, spec.target, spec.weights) == ("best.pth", "yolox-s", path)
    assert dict(spec.options) == {"class_names": ("a", "b", "c"), "size": 512}
    assert dict(parse_model(f"yolox-s={path},names=data.yaml").options) == {"class_names": "data.yaml"}
    for bad, message in ((f"{path},size=big", "whole number"), (f"{path},size=1,size=2", "repeated"),
                         (f"{path},names=", "empty")):
        with pytest.raises(ValueError, match=message):
            parse_model(bad)

    for run in ("a", "b"):
        folder = tmp_path / run / "weights"
        folder.mkdir(parents=True)
        (folder / "best.pth").write_bytes(custom_yolox.read_bytes())
    two = [str(tmp_path / run / "weights" / "best.pth") for run in ("a", "b")]
    assert [s.label for s in parse_models(two)] == ["a-weights-best.pth", "b-weights-best.pth"]
    sizes = parse_models([f"{path},size=320", f"{path},size=640"])
    assert [s.label for s in sizes] == ["best.pth-320", "best.pth-640"]


def test_compare_passes_the_options_to_load(tmp_path, monkeypatch, custom_yolox):
    pytest.importorskip("hotcoco")
    from odii.eval import compare

    seen = []
    monkeypatch.setattr(odii, "load", lambda name, **kw: seen.append((name, kw)))
    monkeypatch.setattr(odii, "load_dataset", lambda *a, **k: None)
    monkeypatch.setattr(compare, "to_markdown", lambda doc: "")
    monkeypatch.setattr(compare, "compare_models", lambda models, *a, load, **k: (
        [load(m) for m in models], {"failed": []})[1])
    assert cli.main(["compare", "d", f"{custom_yolox},names=a,b,c,size=320", "--device", "cpu"]) == 0
    assert seen == [("yolox-s", {"weights": str(custom_yolox), "device": "cpu", "size": 320,
                                 "class_names": ("a", "b", "c")})]
