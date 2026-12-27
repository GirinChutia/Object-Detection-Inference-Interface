"""RF-DETR and D-FINE ONNX bundles: export patches, parity, manifest, and torch-free loading."""

import json
import subprocess
import sys
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import odii
from odii.eval.diff import compare_detections
from odii.models.detr import DetrPostprocessor, DetrPreprocessor
from odii.pipeline import load_coco_names
from odii.runtime import _detr_export
from odii.runtime.bundle import _deserialize_post, _deserialize_pre, _serialize_post, _serialize_pre

RF_NA_IDS = {0, 12, 26, 29, 30, 45, 66, 68, 69, 71, 83}
MODERN_SPELLINGS = {"motorbike": "motorcycle", "aeroplane": "airplane", "sofa": "couch",
                    "pottedplant": "potted plant", "diningtable": "dining table",
                    "tvmonitor": "tv"}


def _tiny_rf_dict():
    d = json.loads(files("odii").joinpath("data/detr/rfdetr-n.json").read_text())
    d["backbone_config"].update(hidden_size=64, num_attention_heads=2)
    names, it = {}, iter(load_coco_names())
    for i in range(91):
        names[i] = "N/A" if i in RF_NA_IDS else next(it)
    d.update(d_model=64, decoder_ffn_dim=128, decoder_self_attention_heads=4,
             decoder_cross_attention_heads=4, num_labels=91, num_queries=10,
             id2label={str(k): v for k, v in names.items()})
    return d


def _tiny_dfine_dict():
    d = json.loads(files("odii").joinpath("data/detr/dfine-n.json").read_text())
    d["num_queries"] = 10
    names = [MODERN_SPELLINGS.get(n, n) for n in load_coco_names()]
    d["id2label"] = {str(i): n for i, n in enumerate(names)}
    d["num_labels"] = 80
    return d


def _save_hf(config_dict: dict, folder: Path) -> Path:
    import torch
    from transformers import AutoConfig, AutoModelForObjectDetection

    torch.manual_seed(0)
    cfg = AutoConfig.for_model(**config_dict)
    model = AutoModelForObjectDetection.from_config(cfg).eval()
    # Untrained HGNetV2 activations decay to ~1e-12 and tie all encoder queries;
    # calibrating BatchNorm stats keeps TopK selection deterministic across CPUs.
    if config_dict.get("model_type") == "d_fine":
        pre = DetrPreprocessor(96, resize="pil", normalize=False, stride=32)
        x, _ = pre(_images()[0])
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.reset_running_stats()
                m.momentum = None
                m.train()
        with torch.no_grad():
            model(pixel_values=torch.from_numpy(x))
        model.eval()
    model.save_pretrained(folder)
    return folder


def _images(seed=3):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, (s, s + 17, 3), dtype=np.uint8) for s in (60, 90, 120)]


def _assert_boxes_match(torch_dets, onnx_dets):
    m = compare_detections(torch_dets, onnx_dets, iou_match=0.5)
    assert m["only_baseline"] == 0 and m["only_candidate"] == 0
    assert m["mean_iou"] > 0.999
    assert abs(m["mean_score_delta"]) < 1e-4


@pytest.fixture(scope="module")
def rf_bundle(tmp_path_factory):
    pytest.importorskip("transformers")
    root = tmp_path_factory.mktemp("rf_export")
    src = _save_hf(_tiny_rf_dict(), root / "src")
    det = odii.load("rfdetr-n", weights=str(src), size=64, device="cpu")
    out = odii.export(det, root / "bundle", verify=True, verify_images=_images()[:2])
    return det, out


@pytest.fixture(scope="module")
def dfine_bundle(tmp_path_factory):
    pytest.importorskip("transformers")
    root = tmp_path_factory.mktemp("df_export")
    src = _save_hf(_tiny_dfine_dict(), root / "src")
    det = odii.load("dfine-n", weights=str(src), size=96, device="cpu")
    out = odii.export(det, root / "bundle", verify=True, verify_images=_images()[:2])
    return det, out


@pytest.mark.parametrize("fixture", ["rf_bundle", "dfine_bundle"])
def test_bundle_matches_pytorch_for_one_image_and_a_batch(fixture, request):
    det, out = request.getfixturevalue(fixture)
    bundle = odii.load(str(out), device="cpu", providers=["CPUExecutionProvider"])
    assert bundle.model.session.get_outputs()[0].name == "logits"
    assert bundle.model.session.get_outputs()[1].name == "boxes"
    assert bundle.pre.size == det.pre.size
    imgs = _images()
    single = bundle(imgs[1], conf=0.0)
    _assert_boxes_match(det(imgs[1], conf=0.0), single)
    batch = bundle(imgs, conf=0.0)
    for img, got in zip(imgs, batch):
        _assert_boxes_match(det(img, conf=0.0), got)


def test_bundle_default_provider_is_cpu_for_detr(rf_bundle):
    _, out = rf_bundle
    manifest = json.loads((out / "odii.json").read_text())
    assert manifest["default_providers"] == ["CPUExecutionProvider"]
    assert manifest["pre"]["type"] == "DetrPreprocessor"
    assert manifest["post"]["type"] == "DetrPostprocessor"
    bundle = odii.load(str(out), device="cpu")
    assert bundle.model.session.get_providers() == ["CPUExecutionProvider"]


def test_bundle_fixes_input_size_so_tta_scales_fail_clearly(dfine_bundle):
    _, out = dfine_bundle
    bundle = odii.load(str(out), device="cpu")
    with pytest.raises(ValueError, match="fixed"):
        odii.tta(bundle, scales=(1.0, 1.25))


def test_bundle_loads_without_torch_or_transformers(dfine_bundle, tmp_path):
    _, out = dfine_bundle
    script = tmp_path / "run.py"
    script.write_text(
        "import sys\n"
        "class _Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('torch', 'transformers'):\n"
        "            raise ImportError('blocked ' + name)\n"
        "sys.meta_path.insert(0, _Block())\n"
        "import numpy as np, odii\n"
        f"det = odii.load({str(out)!r}, providers=['CPUExecutionProvider'])\n"
        "img = np.zeros((70, 90, 3), np.uint8)\n"
        "print(len(det(img, conf=0.0)))\n"
        "assert 'torch' not in sys.modules and 'transformers' not in sys.modules\n"
    )
    done = subprocess.run([sys.executable, str(script)], check=False, capture_output=True,
                          text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "300"


def test_patches_are_undone_after_export_and_after_an_error(tmp_path, monkeypatch):
    import torch
    from transformers.models.d_fine import modeling_d_fine as dfine_mod
    from transformers.models.rf_detr import modeling_rf_detr as rf_mod

    rf_src = _save_hf(_tiny_rf_dict(), tmp_path / "rf")
    det = odii.load("rfdetr-n", weights=str(rf_src), size=64, device="cpu")
    cls = rf_mod.RfDetrDinov2Embeddings
    original = vars(cls)["interpolate_pos_encoding"]

    def boom(*args, **kwargs):
        raise RuntimeError("exporter failed")

    monkeypatch.setattr(torch.onnx, "export", boom)
    with pytest.raises(RuntimeError, match="exporter failed"):
        odii.export(det, tmp_path / "bad", verify=False)
    assert vars(cls)["interpolate_pos_encoding"] is original
    assert not (tmp_path / "bad").exists()

    df_src = _save_hf(_tiny_dfine_dict(), tmp_path / "df")
    dfine_det = odii.load("dfine-n", weights=str(df_src), size=96, device="cpu")
    builder = dfine_mod.build_2d_sinusoidal_position_embedding
    with pytest.raises(RuntimeError, match="exporter failed"):
        odii.export(dfine_det, tmp_path / "bad2", verify=False)
    assert dfine_mod.build_2d_sinusoidal_position_embedding is builder


def test_missing_patch_target_raises_with_transformers_version(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    import transformers
    from transformers.models.rf_detr import modeling_rf_detr as rf_mod

    monkeypatch.delattr(rf_mod.RfDetrDinov2Embeddings, "interpolate_pos_encoding")
    with pytest.raises(RuntimeError, match=transformers.__version__), \
            _detr_export.export_patches("rf_detr", None, (64, 64)):
        pass
    with pytest.raises(RuntimeError, match=transformers.__version__), \
            _detr_export._patched_attr(_detr_export._DFINE, None, "no_such_function", None):
        pass


def test_other_models_get_a_no_op_patch():
    import contextlib

    assert isinstance(_detr_export.export_patches(None, None, (8, 8)), contextlib.nullcontext)
    assert isinstance(_detr_export.export_patches("yolos", None, (8, 8)),
                      contextlib.nullcontext)


def test_half_precision_is_rejected_up_front_for_dfine(tmp_path):
    pre = DetrPreprocessor(64, resize="linear", normalize=True)
    post = DetrPostprocessor(80)
    from odii.pipeline import Pipeline
    from odii.stages import ModelStage

    torch = pytest.importorskip("torch")
    dfine = torch.nn.Module()
    dfine.hf = SimpleNamespace(config=SimpleNamespace(model_type="d_fine"))
    stage = ModelStage(module=dfine, input_format=pre.output_format,
                       output_format="detr_logits_cxcywh", num_classes=80)
    pipe = Pipeline(pre, stage, post, class_names=load_coco_names())
    with pytest.raises(ValueError, match="FP16 export"):
        odii.export(pipe, tmp_path / "half", half=True, verify=False)
    assert not (tmp_path / "half").exists()


def test_manifest_round_trip_keeps_detr_settings():
    pre = DetrPreprocessor((48, 96), resize="pil", normalize=True, stride=32, min_size=32)
    post = DetrPostprocessor(3, class_ids=[1, 3, 7], max_dets=25)
    pre2 = _deserialize_pre(json.loads(json.dumps(_serialize_pre(pre))))
    post2 = _deserialize_post(json.loads(json.dumps(_serialize_post(post))))
    assert (pre2.size, pre2.resize, pre2.normalize, pre2.stride, pre2.min_size) == (
        (48, 96), "pil", True, 32, 32)
    assert (post2.num_classes, post2.class_ids, post2.max_dets) == (3, [1, 3, 7], 25)


def test_weights_win_over_a_folder_with_the_model_name(tmp_path, monkeypatch):
    bundle = tmp_path / "yolox-s"
    bundle.mkdir()
    (bundle / "odii.json").write_text("{}")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"nope\.pth"):  # the model, not the folder
        odii.load("yolox-s", weights="nope.pth")
