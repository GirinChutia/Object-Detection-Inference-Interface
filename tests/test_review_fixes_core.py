"""Regression tests for code-review findings: models, legacy, I/O, eval, export, registry."""

from __future__ import annotations

import importlib
import json
import threading
import warnings

import cv2
import numpy as np
import pytest

import odii
from odii import Pipeline, cli, registry
from odii.detections import Detections
from odii.eval.diff import compare_detections
from odii.io.exports import export_yolo_dir
from odii.io.stream import stream
from odii.models.yolov6 import ALIASES, Yolov6Postprocessor, Yolov6Preprocessor
from odii.models.yolov7 import Yolov7Preprocessor
from odii.post import QualityGate, YoloNMS
from odii.pre import Letterbox, Windowing
from odii.stages import ModelStage
from odii.weights import load_checkpoint, module_aliases


class _ZeroModel(ModelStage):
    is_torch = False

    def __init__(self, input_format="rgb_float01_nchw"):
        super().__init__(input_format=input_format, output_format="yolo_xywh_obj_cls")
        self.shapes: list[tuple] = []

    def __call__(self, x):
        self.shapes.append(x.shape)  # a list batch has no .shape
        return np.zeros((x.shape[0], 1, 6), np.float32)


# 1 -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module, anchors", [("models.effidehead", 1), ("models.heads.effidehead_fuseab", 3)]
)
def test_yolov6_ml_heads_unpickle(tmp_path, module, anchors):
    torch = pytest.importorskip("torch")
    channels = [8] * 11
    path = tmp_path / "head.pt"
    with module_aliases(ALIASES):  # pickle under `yolov6.*`, like a real checkpoint
        mod = importlib.import_module(f"yolov6.{module}")
        layers = mod.build_effidehead_layer(channels, anchors, 2, reg_max=16)
        extra = {"anchors": [[10, 13, 16, 30, 33, 23]] * 3} if anchors == 3 else {}
        head = mod.Detect(2, num_layers=3, head_layers=layers, reg_max=16, **extra)
        assert type(head).__module__ == f"yolov6.{module}"
        torch.save({"model": head}, path)

    loaded = load_checkpoint(path, aliases=ALIASES, trust=True)["model"].eval()
    feats = [torch.zeros(1, 8, n, n) for n in (8, 4, 2)]
    with torch.no_grad():
        out = loaded(feats)
    assert out.shape == (1, 8 * 8 + 4 * 4 + 2 * 2, 4 + 1 + 2)


# 2 -----------------------------------------------------------------------------


def test_legacy_honours_size_without_mutating_pipeline():
    from odii.legacy import INFERENCE

    model = _ZeroModel()
    pipe = Pipeline(Yolov6Preprocessor(640), model, Yolov6Postprocessor(), class_names=["a"])
    with pytest.warns(DeprecationWarning):
        inf = INFERENCE("yolov6", {"weights": "x.pt"})
    inf._pipeline = pipe
    img = np.zeros((480, 480, 3), np.uint8)

    inf.infer_yolov6(img, img_size=320)
    inf.infer_yolov6(img)
    assert [s[2:] for s in model.shapes] == [(320, 320), (640, 640)]
    assert pipe.pre.size == 640


def test_legacy_warns_for_ignored_num_classes():
    from odii.legacy import INFERENCE
    from odii.models.yolox import YoloxPostprocessor, YoloxPreprocessor

    model = _ZeroModel("yolox_bgr255_nchw")
    model.output_format = "yolox_decoded_xywh_obj_cls"
    pipe = Pipeline(YoloxPreprocessor(640), model, YoloxPostprocessor(1), class_names=["a"])
    with pytest.warns(DeprecationWarning):
        inf = INFERENCE("yolox_s", {"weights": "x.pth"})
    inf._pipeline = pipe
    img = np.zeros((100, 100, 3), np.uint8)
    with pytest.warns(UserWarning, match="num_classes"):
        inf.infer_yolox(img, test_size=(416, 416), num_classes=3)
    assert model.shapes[-1][2:] == (416, 416)


# 10 ----------------------------------------------------------------------------


def test_diff_matches_by_class_name():
    box = [[0, 0, 10, 10]]
    a = Detections(box, [0.9], [0], ["cat", "dog"])
    b = Detections(box, [0.9], [1], ["dog", "cat"])
    assert compare_detections(a, b)["matched"] == 1
    c = Detections(box, [0.9], [0], ["dog", "cat"])  # same id, different class
    assert compare_detections(a, c)["matched"] == 0
    assert compare_detections(a, Detections(box, [0.9], [0]))["matched"] == 1  # no names
    dup = Detections(box, [0.9], [1], ["x", "x"])  # duplicate names stay distinct
    assert compare_detections(dup, Detections(box, [0.9], [0], ["x", "x"]))["matched"] == 0
    assert compare_detections(dup, dup)["matched"] == 1


def test_html_report_matches_by_class_name():
    from odii.eval.diff import ImageDiff
    from odii.eval.report import _match

    box = [[0, 0, 10, 10]]
    item = ImageDiff("x", 1, 0, 0, 1.0, 0.0, 1.0, 1.0,
                     baseline=Detections(box, [0.9], [0], ["cat", "dog"]),
                     candidate=Detections(box, [0.9], [1], ["dog", "cat"]))
    assert len(_match(item, 0.5)[0]) == 1


# 11 ----------------------------------------------------------------------------


def test_windowing_survives_non_finite_pixels():
    img = np.linspace(0, 1000, 100, dtype=np.float32).reshape(10, 10)
    img[0, 0], img[0, 1], img[0, 2] = np.nan, np.inf, -np.inf
    out = Windowing()(img)[..., 0]
    assert out[5, 5] > 0 and out[9, 9] == 255
    assert (out[0, 0], out[0, 1], out[0, 2]) == (0, 255, 0)
    assert not Windowing()(np.full((4, 4), np.nan, np.float32)).any()


# 16 ----------------------------------------------------------------------------


def test_triage_review_files_do_not_collide_across_streams(tmp_path):
    def detector(image, conf=None, iou=None):
        return Detections([[0, 0, 4, 4]], [0.3], [0], ["a"])

    gate = QualityGate(accept_conf=0.5, review_conf=0.2, review_dir=tmp_path)
    frames = [np.zeros((8, 8, 3), np.uint8)] * 2
    for drop in (False, False, True):
        results = list(stream(detector, frames, triage_gate=gate, drop_frames=drop))
        assert results
    names = sorted(p.name for p in tmp_path.glob("*.jpg"))
    assert len(names) >= 5
    assert len({n.split("_frame_")[0] for n in names}) == 3


# 17 ----------------------------------------------------------------------------


def test_export_yolo_dir_keeps_colliding_stems(tmp_path):
    det = Detections([[0, 0, 4, 4]], [0.9], [0], ["a"])
    sources = ["cam1/0001.jpg", "cam2/0001.jpg", "v.mp4", "v.mp4", "solo.jpg", "x/A.jpg", "x/a.jpg"]
    with pytest.warns(UserWarning, match="share a file stem"):
        export_yolo_dir([(s, (8, 8), det) for s in sources], tmp_path)
    names = sorted(p.stem for p in tmp_path.iterdir())
    assert len(names) == len(sources)
    assert {"solo", "cam1_0001", "cam2_0001", "v_000000", "v_000001"} <= set(names)


def test_export_yolo_dir_unique_stems_unchanged(tmp_path):
    det = Detections([[0, 0, 4, 4]], [0.9], [0], ["a"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        export_yolo_dir([("d/a.jpg", (8, 8), det), ("d/b.jpg", (8, 8), det)], tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.txt", "b.txt"]


# 18 ----------------------------------------------------------------------------


def test_bench_groups_mixed_shapes():
    model = _ZeroModel()
    pipe = Pipeline(Yolov7Preprocessor(320), model, YoloNMS(), class_names=["a"])
    images = [np.zeros((240, 320, 3), np.uint8), np.zeros((320, 240, 3), np.uint8)]
    report = odii.bench(pipe, images, batch_sizes=(2,), runs=1, warmup=0)
    assert report.rows[0].model_ms is not None


# 20 ----------------------------------------------------------------------------


def test_registry_is_case_insensitive():
    factory = lambda **kw: None
    registry.register("My-Model", factory, aliases=("MM",))
    try:
        assert registry.resolve("My-Model").factory is factory
        assert registry.resolve("mm").factory is factory
        assert "my-model" in [m["name"] for m in registry.list_models()]
    finally:
        registry.unregister("MY-MODEL")
    with pytest.raises(KeyError):
        registry.resolve("mm")


# 13 ----------------------------------------------------------------------------


def _darknet_like_pipe():
    model = _ZeroModel()
    return Pipeline(Letterbox(32), model, YoloNMS(), class_names=["a"])


def _write_onnx(pipe, path, **kwargs):
    path.write_bytes(b"new model")


class _Session:
    """Stands in for an onnxruntime session of the exported model."""

    def __init__(self, score):
        self.score = score

    def get_inputs(self):
        meta = type("M", (), {"name": "images", "type": "tensor(float)", "shape": [1, 3, 32, 32]})
        return [meta()]

    def get_outputs(self):
        return [type("O", (), {"name": "output"})()]

    def run(self, names, feed):
        out = np.zeros((len(feed["images"]), 1, 6), np.float32)
        out[:, 0] = [16, 16, 8, 8, self.score, 1.0]
        return [out]


class _FixedModel(_ZeroModel):
    def __call__(self, x):
        return _Session(0.9).run(None, {"images": x})[0]


def _export_pipe():
    return Pipeline(Letterbox(32), _FixedModel(), YoloNMS(), class_names=["a"])


def test_failed_export_leaves_no_bundle_and_keeps_previous(tmp_path):
    out = tmp_path / "bundle"
    with pytest.raises(AssertionError):
        odii.export(_export_pipe(), out, _onnx_exporter=_write_onnx, _verify_session=_Session(0.0))
    assert list(tmp_path.iterdir()) == []

    out.mkdir()
    (out / "model.onnx").write_bytes(b"good")
    (out / "odii.json").write_text("{}")
    (out / "notes.txt").write_text("mine")
    with pytest.raises(AssertionError):
        odii.export(_export_pipe(), out, _onnx_exporter=_write_onnx, _verify_session=_Session(0.0))
    assert (out / "model.onnx").read_bytes() == b"good"
    assert (out / "odii.json").read_text() == "{}"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bundle"]

    odii.export(_export_pipe(), out, _onnx_exporter=_write_onnx, _verify_session=_Session(0.9))
    assert (out / "model.onnx").read_bytes() == b"new model"
    assert json.loads((out / "odii.json").read_text())["schema_version"] == 1
    assert sorted(p.name for p in out.iterdir()) == ["model.onnx", "notes.txt", "odii.json"]


def test_cli_export_parity_failure_exits_nonzero(monkeypatch, tmp_path, capsys):
    def fail(*args, **kwargs):
        raise AssertionError("Regression detected: miss_rate")

    monkeypatch.setattr(odii, "load", lambda *a, **k: object())
    monkeypatch.setattr(odii, "export", fail)
    rc = cli.main(["export", "yolov7", "--weights", "w.pt", "--out", str(tmp_path / "b")])
    assert rc == 1
    assert "parity check failed" in capsys.readouterr().err


# 15 ----------------------------------------------------------------------------


class _Cap:
    """``good`` frames per connection, then a failed read."""

    opened = 0

    def __init__(self, good, count):
        self.left, self.count = good, count
        type(self).opened += 1

    def isOpened(self):
        return True

    def get(self, prop):
        return self.count

    def read(self):
        if self.left == 0:
            return False, None
        self.left -= 1
        return True, np.zeros((4, 4, 3), np.uint8)

    def release(self):
        pass


@pytest.mark.parametrize(
    "url, count, good, connections, frames",
    [
        ("http://h/clip.mp4?token=a.m3u8", 0, 3, 1, 3),  # finite by extension
        ("http://h/clip", 3, 3, 1, 3),  # finite by frame count
        ("http://h/live.m3u8", -9e18, 1, 4, 4),  # live: reconnects, but not forever
        ("rtsp://h/cam.mp4", 100, 1, 4, 4),  # rtsp is always live
    ],
)
def test_http_sources(monkeypatch, url, count, good, connections, frames):
    class Cap(_Cap):
        opened = 0

    monkeypatch.setattr(cv2, "VideoCapture", lambda _src: Cap(good, count))
    seen: list = []

    def run():
        detector = lambda image, **kw: Detections()
        for result in stream(detector, url, max_reconnects=3, reconnect_delay=0.0):
            seen.append(result)
            if len(seen) > 50:
                break

    run()
    assert len(seen) == frames
    assert Cap.opened == connections


def test_long_lived_connection_restores_reconnect_budget(monkeypatch):
    monkeypatch.setattr(cv2, "VideoCapture", lambda _src: _Cap(40, -1))
    detector = lambda image, **kw: Detections()
    results = stream(detector, "rtsp://h/cam", max_reconnects=1, reconnect_delay=0.0,
                          max_frames=200)
    assert sum(1 for _ in results) == 200


# 19 ----------------------------------------------------------------------------


def test_shadow_submit_racing_close_does_not_hang_flush(tmp_path, monkeypatch):
    shadow_mod = importlib.import_module("odii.enhancers.shadow")

    def detector(image, **kw):
        return Detections()

    sh = shadow_mod.shadow(detector, detector, tmp_path)
    original = shadow_mod._snapshot

    def close_midway(det):
        sh.close()  # lands after _submit's first check, before its enqueue
        return original(det)

    monkeypatch.setattr(shadow_mod, "_snapshot", close_midway)
    sh(np.zeros((8, 8, 3), np.uint8))
    waiter = threading.Thread(target=sh.flush, daemon=True)
    waiter.start()
    waiter.join(timeout=5.0)
    assert not waiter.is_alive()
    assert sh.stats["dropped"] == 1


class _Cfg(dict):
    __getattr__ = dict.__getitem__


@pytest.mark.parametrize("fuse_ab", [False, True])
def test_yolov6_ml_architecture_loads_and_runs(tmp_path, fuse_ab):
    """A tiny m/l-style model (CSP backbone, non-distill head) through ``odii.load``."""
    torch = pytest.importorskip("torch")
    from odii._vendor.yolov6.models.yolo import Model

    config = _Cfg(
        training_mode="repvgg",
        model=_Cfg(
            depth_multiple=0.2,
            width_multiple=0.125,
            backbone=_Cfg(type="CSPBepBackbone", num_repeats=[1, 6, 12, 18, 6],
                          out_channels=[64, 128, 256, 512, 1024], csp_e=0.5),
            neck=_Cfg(type="CSPRepPANNeck", num_repeats=[12, 12, 12, 12],
                      out_channels=[256, 128, 128, 256, 256, 512], csp_e=0.5),
            head=_Cfg(num_layers=3, use_dfl=True, reg_max=16,
                      anchors_init=[[10, 13, 16, 30, 33, 23]] * 3),
        ),
    )
    path = tmp_path / "m.pt"
    torch.save({"model": Model(config, num_classes=2, fuse_ab=fuse_ab), "ema": None}, path)

    pipe = odii.load("yolov6s", weights=path, device="cpu", class_names=["a", "b"], trust=True)
    assert len(pipe(np.zeros((96, 128, 3), np.uint8), conf=0.9)) == 0
