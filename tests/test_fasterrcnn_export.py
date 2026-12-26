"""Faster R-CNN as an ONNX bundle, and under tta(), tiled() and ensemble().

Without weights, the seeded random models of test_fasterrcnn.py stand in for trained ones.
They have many proposals and candidates with equal or nearly equal scores, so which ones the
RPN cut and NMS keep is arbitrary and differs between runtimes. These tests keep every anchor,
turn NMS off and compare every candidate. The tests with COCO weights run both as they ship.
"""

from __future__ import annotations

import json
import subprocess
import sys
import warnings

import cv2
import numpy as np
import pytest
from test_fasterrcnn import (
    IMAGES,
    PHOTOS,
    _coco_file,
    _make_usable,
    _model,
    _no_downloads,  # noqa: F401 - the autouse fixture applies here too
    _photo,
    _rescale_output,
    _save,
    _tensor,
)

import odii
from odii import cli
from odii.enhancers._chain import scale_detector
from odii.models._catalog import FASTERRCNN_VARIANTS
from odii.runtime import bundle as bundle_mod

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

NAMES = ["a", "b", "c"]
NAME = "fasterrcnn-mobilenet-320"
SIZE = 96  # small, because every anchor is kept
CPU = ["CPUExecutionProvider"]
# none is the traced 96x96; the last two pad to one tensor shape with different image sizes
SHAPES = [(160, 266), (230, 160), (97, 301), (300, 170), (120, 190), (120, 188)]


def _stand_in(variant):
    """A random model that is as well conditioned as a trained one.

    _make_usable takes the batch norm statistics from one image, which leaves some channels
    with almost no variance. They magnify float rounding until two runtimes disagree on a
    score by more than 1e-4.
    """
    model = _model(variant, 4)
    model.transform.min_size, model.transform.max_size = (256,), 320  # quick calibration
    _make_usable(model)
    for norm in model.backbone.modules():
        if isinstance(norm, torch.nn.BatchNorm2d):
            norm.running_var.clamp_(min=10 * float(norm.running_var.mean()))
    image = _tensor(_photo(256, 320))
    head, predictor = model.rpn.head, model.roi_heads.box_predictor
    with torch.no_grad():
        layers = [(block[0], 1.0) for block in model.backbone.fpn.layer_blocks]
        layers += [(head.cls_logits, 1.0), (head.bbox_pred, 0.1),
                   (predictor.cls_score, 2.0), (predictor.bbox_pred, 0.5)]
        for layer, std in layers:
            _rescale_output(model, layer, std, image)
    return model


def _images(shapes=SHAPES):
    return [_photo(h, w, PHOTOS[i % len(PHOTOS)]) for i, (h, w) in enumerate(shapes)]


def _differences(a, b):
    """(largest box difference in px, largest score difference) of two matching Detections."""
    assert len(a) == len(b)
    free = np.ones(len(b), bool)
    box = score = 0.0
    for i in range(len(a)):
        distance = np.abs(b.xyxy - a.xyxy[i]).max(axis=1)
        other = (b.class_ids != a.class_ids[i]) | (np.abs(b.scores - a.scores[i]) > 1e-4)
        distance[~free | other] = np.inf
        j = int(distance.argmin())
        assert distance[j] <= 0.01, (a.xyxy[i], a.scores[i])
        free[j] = False
        box = max(box, float(distance[j]))
        score = max(score, abs(float(b.scores[j] - a.scores[i])))
    return box, score


def _assert_equal(det, loaded, images, **kwargs):
    """One image at a time and all of them in one call."""
    batched = loaded(images, **kwargs)
    for image, together in zip(images, batched):
        reference = det(image, **kwargs)
        assert len(reference) > 0
        _differences(reference, loaded(image, **kwargs))
        _differences(reference, together)


def _manifest(bundle):
    return json.loads((bundle / "odii.json").read_text())


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    model = _stand_in("mobilenet-320")
    return _save(tmp_path_factory.mktemp("frcnn_export") / "small_320.pth", model.state_dict())


def _keep_all(det):
    """No RPN cut, no RPN NMS and no final NMS. All of this is saved in a bundle."""
    net = det.model.module
    net.pre_nms_top_n = net.post_nms_top_n = 100_000
    net.rpn_nms_thresh = 1.0
    det.conf, det.iou, det.post.max_dets = 0.05, 1.0, 100_000
    return det


def _load(weights, **kwargs):
    kwargs.setdefault("size", SIZE)
    return _keep_all(odii.load(NAME, weights=weights, class_names=NAMES, device="cpu", **kwargs))


@pytest.fixture(scope="module")
def exported(weights, tmp_path_factory):
    """(PyTorch pipeline, its bundle folder), exported with the checks on."""
    det = _load(weights)
    out = odii.export(det, tmp_path_factory.mktemp("frcnn_bundle") / "b",
                      verify_images=[_photo(200, 260)])
    return det, out


def test_bundle_equals_pytorch_on_other_sizes(exported):
    det, out = exported
    loaded = odii.load(out)
    images = _images()
    first, second = (det.pre(i)[0].shape for i in images[-2:])
    assert first == second
    _assert_equal(det, loaded, images)


def test_bundle_takes_fewer_proposals_than_the_trace(exported):
    det, out = exported
    image = _photo(96, 96)
    det, loaded = scale_detector(det, 1 / 3), scale_detector(odii.load(out), 1 / 3)
    x = det.pre(image)[0]
    assert x.shape == (1, 3, 32, 32)
    scores, boxes = det.model(x)
    onnx_scores, onnx_boxes = loaded.model(x)
    assert onnx_scores.shape == tuple(scores.shape) and scores.shape[1] == 45  # every anchor
    # tied proposals can come out in another order, so match each to its nearest
    for score, box in zip(scores[0].numpy(), boxes[0].numpy()):
        distance = np.abs(onnx_boxes[0] - box).max(axis=(1, 2))
        distance[np.abs(onnx_scores[0] - score).max(axis=1) > 1e-4] = np.inf
        assert distance.min() <= 0.01


def test_manifest_and_graph(exported):
    _, out = exported
    manifest = _manifest(out)
    assert manifest["model"]["output_format"] == "fasterrcnn_scores_boxes"
    assert manifest["default_providers"] == CPU
    assert manifest["pre"] == {"type": "ShortestEdgeResize", "size": SIZE, "base_size": 320,
                               "base_max_size": 640, "stride": 32}
    assert manifest["post"] == {"type": "FasterRCNNPostprocessor", "num_classes": 3,
                                "class_ids": [1, 2, 3], "max_dets": 100000}
    session = ort.InferenceSession(str(out / "model.onnx"), providers=CPU)
    assert session.get_inputs()[0].shape == ["batch", 3, "height", "width"]
    assert [o.name for o in session.get_outputs()] == ["scores", "boxes"]
    assert session.get_outputs()[0].shape[:2] == ["batch", "proposals"]


def test_random_r50_bundle(tmp_path):
    model = _stand_in("r50")
    path = _save(tmp_path / "r50.pth", model.state_dict())
    det = _keep_all(odii.load("fasterrcnn-r50", weights=path, class_names=NAMES, device="cpu",
                            size=64))
    out = odii.export(det, tmp_path / "b", verify_images=[_photo(200, 260)])
    _assert_equal(det, odii.load(out), _images([(150, 333)]))


@pytest.mark.parametrize("size", [130, 171])
def test_custom_size_round_trips(weights, tmp_path, size):
    det = _load(weights, size=size)
    out = odii.export(det, tmp_path / "b", verify=False)
    loaded = odii.load(out, size=size)
    assert (loaded.pre.size, loaded.pre.max_size, loaded.pre.stride) == (
        size, det.pre.max_size, 32)
    images = _images([(300, 900), (201, 203), (777, 333)])
    for image in images:
        (x, meta), (y, other) = det.pre(image), loaded.pre(image)
        assert np.array_equal(x, y) and meta == other
    _assert_equal(det, loaded, images[:2])
    for new in (100, 333, 500, 801):  # max_size keeps following size
        a, b = scale_detector(det, new / size).pre, scale_detector(loaded, new / size).pre
        assert (a.size, a.max_size) == (b.size, b.max_size) == (new, 640 * new / 320)


def test_half_is_refused_before_any_file(weights, tmp_path):
    with pytest.raises(ValueError, match="FP16 export .* Faster R-CNN"):
        odii.export(_load(weights), tmp_path / "half", half=True)
    assert list(tmp_path.iterdir()) == []


def test_force_fixed_size_changes_nothing(weights, tmp_path):
    det = _load(weights)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Forcing fixed_size")
        warnings.simplefilter("error", torch.jit.TracerWarning)
        out = odii.export(det, tmp_path / "b", force_fixed_size=True, verify=False)
    assert det.pre.fixed_size is False
    loaded = odii.load(out)
    assert loaded.pre.fixed_size is False
    _assert_equal(det, loaded, _images(SHAPES[:2]))


def test_static_batch_keeps_height_and_width_dynamic(weights, tmp_path):
    det = _load(weights)
    out = odii.export(det, tmp_path / "b", dynamic_batch=False, verify=False)
    session = ort.InferenceSession(str(out / "model.onnx"), providers=CPU)
    assert session.get_inputs()[0].shape == [1, 3, "height", "width"]
    loaded = odii.load(out)
    for image in _images(SHAPES[:2]):
        _differences(det(image), loaded(image))


def test_providers(exported, monkeypatch):
    _, out = exported
    seen = []

    class _Stage(bundle_mod.OnnxStage):
        def __init__(self, path, **kwargs):
            seen.append(kwargs["providers"])
            super().__init__(path, **{**kwargs, "providers": CPU})

    monkeypatch.setattr(bundle_mod, "OnnxStage", _Stage)
    monkeypatch.setattr(bundle_mod, "_coreml_ready", lambda: True)
    monkeypatch.setattr(bundle_mod, "_cuda_ready", lambda: False)
    odii.load(out)
    monkeypatch.setattr(bundle_mod, "_cuda_ready", lambda: True)
    odii.load(out)
    odii.load(out, device="cpu")
    odii.load(out, providers=["CoreMLExecutionProvider"])
    assert seen == [CPU, None, CPU, ["CoreMLExecutionProvider"]]  # None picks CUDA


def test_loaded_bundle_size_and_warmup(exported):
    _, out = exported
    loaded = odii.load(out, size=SIZE)
    loaded.warmup(n=1)
    for wrong in (320, (SIZE, SIZE)):
        with pytest.raises(ValueError, match="shorter side 96"):
            odii.load(out, size=wrong)


def test_bundle_runs_without_torch(exported):
    _, out = exported
    code = """
import sys
import cv2
import odii
det = odii.load(sys.argv[1])
image = cv2.resize(cv2.imread(sys.argv[2]), (260, 200))
det.warmup(n=1)
assert len(det(image)) > 0
assert all(len(d) > 0 for d in det([image, image[:150]]))
assert len(odii.tta(det, scales=(1.0, 1.5))(image)) > 0
assert "torch" not in sys.modules and "torchvision" not in sys.modules
"""
    proc = subprocess.run([sys.executable, "-c", code, str(out), str(IMAGES / PHOTOS[0])],
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_cli_export(weights, tmp_path, capsys):
    image = tmp_path / "verify.png"
    assert cv2.imwrite(str(image), _photo(200, 260))
    out = tmp_path / "b"
    argv = ["export", NAME, "--weights", str(weights), "--names", ",".join(NAMES), "--size",
            str(SIZE), "--device", "cpu", "--verify-image", str(image), "--out", str(out)]
    assert cli.main(argv) == 0
    assert str(out) in capsys.readouterr().out
    assert len(odii.load(out, conf=0.05)(str(image))) > 0
    assert cli.main([*argv[:-1], str(tmp_path / "half"), "--half"]) == 2
    assert "Faster R-CNN" in capsys.readouterr().err
    assert not (tmp_path / "half").exists()


@pytest.mark.parametrize("flips,scales", [
    (("h",), (1.0,)),
    (("h", "v"), (1.0,)),
    ((), (1.5,)),
    (("h",), (0.75, 1.0, 1.5)),
])
def test_tta_on_torch_and_onnx(exported, flips, scales):
    det, out = exported
    loaded = odii.load(out)
    # little padding, so the tensor itself is flipped; then enough that the image is
    for image in (_photo(96, 128), _photo(200, 300)):
        a = odii.tta(det, flips=flips, scales=scales, merge="nms")(image, conf=0.05, iou=1.0)
        b = odii.tta(loaded, flips=flips, scales=scales, merge="nms")(image, conf=0.05, iou=1.0)
        assert len(a) > 0
        _differences(a, b)


def test_tta_scales_change_the_shorter_side(weights):
    det = _load(weights)
    seen = []
    det.model.module.register_forward_pre_hook(lambda _m, args: seen.append(args[0].shape[2:]))
    odii.tta(det, flips=(), scales=(1.0, 0.5, 1.5))(_photo(320, 480))
    assert [tuple(s) for s in seen] == [(96, 160), (64, 96), (160, 224)]
    assert (det.pre.size, det.pre.max_size) == (SIZE, 192)


@pytest.mark.parametrize("wrap", [
    lambda d: odii.tiled(d, tile_size=200, merge="nms"),
    lambda d: odii.ensemble([d, d], merge="nms"),
    lambda d: odii.tta(odii.tiled(d, tile_size=200, merge="nms"), scales=(1.0, 1.5),
                       merge="nms"),
], ids=["tiled", "ensemble", "tta-tiled"])
def test_tiled_and_ensemble(exported, wrap):
    det, out = exported
    image = _photo(200, 300)  # two tiles
    a, b = wrap(det)(image, conf=0.05, iou=1.0), wrap(odii.load(out))(image, conf=0.05, iou=1.0)
    assert len(a) > 0
    _differences(a, b)


@pytest.mark.weights
@pytest.mark.parametrize("variant", list(FASTERRCNN_VARIANTS))
def test_coco_bundle_equals_pytorch(weights_dir, tmp_path, variant):
    det = odii.load(_coco_file(weights_dir, variant), device="cpu")
    photos = [cv2.imread(str(IMAGES / name)) for name in PHOTOS]
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="ONNX parity check is inconclusive")
        out = odii.export(det, tmp_path / "b", verify_images=[str(IMAGES / PHOTOS[0])])
    loaded = odii.load(out)
    worst = [0.0, 0.0]
    for conf in (0.05, det.conf):
        batched = loaded(photos, conf=conf, iou=0.5)
        for photo, together in zip(photos, batched):
            reference = det(photo, conf=conf, iou=0.5)
            assert len(reference) > 0
            for result in (loaded(photo, conf=conf, iou=0.5), together):
                worst = np.maximum(worst, _differences(reference, result))
    for flips, scales in ((("h", "v"), (1.0,)), (("h",), (0.75, 1.25))):
        a = odii.tta(det, flips=flips, scales=scales)(photos[0])
        assert len(a) > 0
        worst = np.maximum(worst, _differences(a, odii.tta(loaded, flips=flips,
                                                           scales=scales)(photos[0])))
    print(f"\n{variant}: boxes within {worst[0]:.6f} px, scores within {worst[1]:.2e}")
