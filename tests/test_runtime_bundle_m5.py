"""Tests for M5 Task 1: Torch-free OnnxStage & ODII bundle manifest."""

from __future__ import annotations

import json
import subprocess
import sys
import warnings

import numpy as np
import pytest

import odii
from odii.pipeline import Pipeline
from odii.post import ClassFilter, SizeFilter, YoloNMS, ZoneFilter
from odii.pre import CLAHE, InputQualityGate, Letterbox, PreHook, ROICrop, Windowing
from odii.runtime import bundle as bundle_mod


class _FakeIO:
    def __init__(self, name: str, type_: str = "tensor(float)"):
        self.name = name
        self.type = type_


class _FakeSession:
    def __init__(
        self,
        outputs,
        *,
        input_name: str = "images",
        input_type: str = "tensor(float)",
        output_names: list[str] | None = None,
    ):
        self._outputs = outputs
        self._input_name = input_name
        self._input_type = input_type
        self._output_names = output_names or [f"out{i}" for i in range(len(outputs))]
        self.calls: list[tuple[list[str], dict[str, np.ndarray]]] = []

    def get_inputs(self):
        return [_FakeIO(self._input_name, self._input_type)]

    def get_outputs(self):
        return [_FakeIO(n) for n in self._output_names]

    def run(self, output_names, input_feed):
        self.calls.append((list(output_names), dict(input_feed)))
        if callable(self._outputs):
            return self._outputs(input_feed[self._input_name])
        return list(self._outputs)


class _CustomHook(PreHook):
    def __call__(self, image: np.ndarray) -> np.ndarray:
        return image


class _CustomFilter:
    def __call__(self, dets):
        return dets


def test_onnx_stage_single_and_multi_output():
    from odii.runtime.onnx import OnnxStage

    batch = np.zeros((2, 3, 64, 64), dtype=np.float32)

    single_out = np.ones((2, 10, 6), dtype=np.float32)
    sess1 = _FakeSession([single_out], output_names=["pred"])
    stage1 = OnnxStage(
        session=sess1,
        input_format="rgb_float01_nchw",
        output_format="yolo_xywh_obj_cls",
        num_classes=1,
    )
    assert stage1.is_torch is False
    assert stage1.runtime_name == "onnx"
    y1 = stage1(batch)
    assert isinstance(y1, np.ndarray)
    np.testing.assert_array_equal(y1, single_out)
    assert sess1.calls[0][0] == ["pred"]
    assert sess1.calls[0][1]["images"].dtype == np.float32
    assert sess1.calls[0][1]["images"].flags.c_contiguous

    boxes = np.zeros((2, 10, 1, 4), dtype=np.float32)
    confs = np.zeros((2, 10, 80), dtype=np.float32)
    sess2 = _FakeSession([boxes, confs], output_names=["boxes", "confs"])
    stage2 = OnnxStage(session=sess2)
    y2 = stage2(batch.astype(np.float64))
    assert isinstance(y2, list)
    assert len(y2) == 2
    assert sess2.calls[0][1]["images"].dtype == np.float32


def test_onnx_stage_casts_float16_when_session_expects_fp16():
    from odii.runtime.onnx import OnnxStage

    out = np.zeros((1, 5, 6), dtype=np.float16)
    sess = _FakeSession([out], input_type="tensor(float16)", output_names=["pred"])
    stage = OnnxStage(session=sess)
    x = np.ones((1, 3, 32, 32), dtype=np.float32)
    stage(x)
    assert sess.calls[0][1]["images"].dtype == np.float16


def test_onnx_stage_missing_onnxruntime_raises_clear_importerror(monkeypatch, tmp_path):
    from odii.runtime.onnx import OnnxStage

    onnx_file = tmp_path / "model.onnx"
    onnx_file.write_bytes(b"fake")
    monkeypatch.setitem(sys.modules, "onnxruntime", None)

    with pytest.raises(ImportError, match=r"odii\[onnx\]"):
        OnnxStage(onnx_file)


def test_onnx_stage_missing_file_raises_filenotfound(tmp_path):
    from odii.runtime.onnx import OnnxStage

    with pytest.raises(FileNotFoundError):
        OnnxStage(tmp_path / "does_not_exist.onnx")


def test_manifest_roundtrip_and_inference_with_fake_session(tmp_path):
    from odii.runtime.bundle import (
        MANIFEST_NAME,
        SCHEMA_VERSION,
        load_bundle,
        serialize_pipeline_manifest,
        write_manifest,
    )
    from odii.runtime.onnx import OnnxStage

    # Build a synthetic prediction in 640x640 letterbox coords:
    # box 1: class 0 ("person") score 0.9 inside ROI+zone, passes size filter
    # box 2: class 1 ("car") score 0.55 (below per-class car conf 0.8)
    # box 3: class 0 tiny box (fails min_area=100)
    def fake_forward(arr: np.ndarray):
        b = arr.shape[0]
        pred = np.zeros((b, 3, 7), dtype=np.float32)
        # Letterbox on a cropped 200x200 image -> r = 3.2, pad = (0, 0)
        # Box centered at (100, 100) w=40 h=40 in crop -> (320, 320, 128, 128) in 640
        pred[:, 0] = [320.0, 320.0, 128.0, 128.0, 0.95, 0.95, 0.0]
        pred[:, 1] = [320.0, 320.0, 128.0, 128.0, 0.9, 0.0, 0.6]
        pred[:, 2] = [320.0, 320.0, 6.0, 6.0, 0.99, 0.99, 0.0]
        return [pred]

    sess = _FakeSession(fake_forward, output_names=["pred"])
    stage = OnnxStage(
        session=sess,
        input_format="rgb_float01_nchw",
        output_format="yolo_xywh_obj_cls",
        num_classes=2,
    )
    pipe = Pipeline(
        Letterbox(size=640, stride=32, pad_value=114),
        stage,
        YoloNMS(agnostic=False, round_boxes=False, merger="soft_nms"),
        class_names=["person", "car"],
        conf={"person": 0.4, "car": 0.8},
        iou=0.45,
        classes=["person", "car"],
        exclude_classes=["car"],
        pre_hooks=[
            ROICrop((10, 20, 210, 220)),
            Windowing(mode="percentile", low=1.0, high=99.0),
            CLAHE(clip_limit=2.0, tile_grid_size=(8, 8)),
        ],
        quality_gate=InputQualityGate(min_blur=0.0, max_dark_ratio=1.0, action="flag"),
        post_filters=[
            SizeFilter(min_area=100.0),
            ZoneFilter([[(0, 0), (300, 0), (300, 300), (0, 300)]], mode="center"),
            ClassFilter(classes=["person", "car"]),
        ],
        provenance=True,
        model_name="yolov5s",
    )

    manifest = serialize_pipeline_manifest(
        pipe,
        model_name="yolov5s",
        onnx_filename="model.onnx",
        source_weights_sha256="abc123",
        onnx_sha256="def456",
    )
    assert manifest["schema_version"] == SCHEMA_VERSION
    assert manifest["model_name"] == "yolov5s"
    assert manifest["onnx_filename"] == "model.onnx"
    assert manifest["source_weights_sha256"] == "abc123"
    assert manifest["onnx_sha256"] == "def456"
    assert manifest.get("partial", False) is False

    out_path = write_manifest(manifest, tmp_path)
    assert out_path == tmp_path / MANIFEST_NAME
    assert json.loads(out_path.read_text(encoding="utf-8"))["schema_version"] == SCHEMA_VERSION

    loaded = load_bundle(tmp_path, provenance=True, _session=sess)
    assert isinstance(loaded.pre, Letterbox)
    assert isinstance(loaded.post, YoloNMS)
    assert loaded.post.merger == "soft_nms"
    assert loaded.class_names == ["person", "car"]
    assert loaded.conf == {"person": 0.4, "car": 0.8}
    assert loaded.iou == 0.45
    assert loaded.classes == ["person", "car"]
    assert loaded.exclude_classes == ["car"]
    assert loaded.weights_sha256 == "def456"
    assert loaded.quality_gate is not None
    assert len(loaded.pre_hooks.hooks) == 3
    assert len(loaded.post_filters) == 3

    img = np.full((240, 240, 3), 120, dtype=np.uint8)
    det = loaded(img)
    assert len(det) == 1
    assert det.labels() == ["person"]
    # ROI offset (10, 20) added to crop box (80, 80, 120, 120) -> (90, 100, 130, 140)
    np.testing.assert_allclose(det.xyxy[0], [90.0, 100.0, 130.0, 140.0], atol=1e-2)
    assert det.meta["provenance"]["runtime"] == "onnx"
    assert det.meta["provenance"]["weights_sha256"] == "def456"
    assert "quality" in det.meta


def test_allow_partial_behavior(tmp_path):
    from odii.runtime.bundle import load_bundle, serialize_pipeline_manifest, write_manifest
    from odii.runtime.onnx import OnnxStage

    sess = _FakeSession([np.zeros((1, 0, 6), dtype=np.float32)], output_names=["pred"])
    stage = OnnxStage(
        session=sess,
        input_format="rgb_float01_nchw",
        output_format="yolo_xywh_obj_cls",
        num_classes=1,
    )
    pipe = Pipeline(
        Letterbox(size=320),
        stage,
        YoloNMS(),
        class_names=["obj"],
        pre_hooks=[_CustomHook()],
        post_filters=[_CustomFilter()],
    )

    with pytest.raises(ValueError, match="_CustomHook"):
        serialize_pipeline_manifest(pipe, allow_partial=False)

    manifest = serialize_pipeline_manifest(pipe, allow_partial=True)
    assert manifest["partial"] is True
    assert "_CustomHook" in manifest["omitted_hooks"]
    assert "_CustomFilter" in manifest["omitted_hooks"]
    write_manifest(manifest, tmp_path)

    with pytest.warns(UserWarning, match="_CustomHook"):
        loaded = load_bundle(tmp_path, _session=sess)
    assert len(loaded.pre_hooks.hooks) == 0
    assert len(loaded.post_filters) == 0


def test_all_builtin_pre_and_post_roundtrip(tmp_path):
    from odii.models.yolov4 import StretchResize
    from odii.models.yolox import YoloxPostprocessor, YoloxPreprocessor
    from odii.runtime.bundle import load_bundle, serialize_pipeline_manifest, write_manifest
    from odii.runtime.onnx import OnnxStage

    cases = [
        (Letterbox(size=320, stride=32, pad_value=128), YoloNMS(agnostic=True, round_boxes=True, merger="diou_nms"), "rgb_float01_nchw", "yolo_xywh_obj_cls"),
        (YoloxPreprocessor(size=416), YoloxPostprocessor(num_classes=5), "yolox_bgr255_nchw", "yolox_decoded_xywh_obj_cls"),
        (StretchResize(width=416, height=320), YoloNMS(), "rgb_float01_nchw", "yolo_xywh_obj_cls"),
    ]
    for i, (pre, post, in_fmt, out_fmt) in enumerate(cases):
        sub = tmp_path / f"case_{i}"
        sess = _FakeSession([np.zeros((1, 0, 6), dtype=np.float32)], output_names=["pred"])
        stage = OnnxStage(session=sess, input_format=in_fmt, output_format=out_fmt, num_classes=5)
        pipe = Pipeline(pre, stage, post, class_names=[f"c{k}" for k in range(5)])
        manifest = serialize_pipeline_manifest(pipe, model_name=f"m{i}")
        write_manifest(manifest, sub)
        loaded = load_bundle(sub, _session=sess)
        assert type(loaded.pre) is type(pre)
        assert type(loaded.post) is type(post)
        assert loaded.model.input_format == in_fmt
        assert loaded.model.output_format == out_fmt


def test_load_bundle_schema_version_and_missing_onnx(tmp_path):
    from odii.runtime.bundle import load_bundle, write_manifest

    write_manifest({"schema_version": 99}, tmp_path)
    with pytest.raises(ValueError, match="schema_version"):
        load_bundle(tmp_path, _session=_FakeSession([np.zeros((1, 0, 6), dtype=np.float32)]))

    write_manifest(
        {
            "schema_version": 1,
            "onnx_filename": "model.onnx",
            "pre": {"type": "Letterbox", "size": 640, "stride": 32, "pad_value": 114},
            "post": {"type": "YoloNMS", "agnostic": False, "round_boxes": False, "merger": "nms"},
            "model": {"input_format": "rgb_float01_nchw", "output_format": "yolo_xywh_obj_cls", "num_classes": 1},
            "class_names": ["obj"],
        },
        tmp_path,
    )
    with pytest.raises(FileNotFoundError, match="model.onnx"):
        load_bundle(tmp_path)


def test_runtime_bundle_does_not_import_torch():
    code = (
        "import sys; "
        "import odii.runtime, odii.runtime.onnx, odii.runtime.bundle; "
        "assert 'torch' not in sys.modules, 'torch was imported!'"
    )
    with warnings.catch_warnings():
        proc = subprocess.run(
            [sys.executable, "-c", code], check=False, capture_output=True, text=True
        )
    assert proc.returncode == 0, proc.stderr


def test_int_class_id_conf_dict_roundtrip(tmp_path):
    from odii.runtime.bundle import load_bundle, serialize_pipeline_manifest, write_manifest
    from odii.runtime.onnx import OnnxStage

    def fake_forward(arr: np.ndarray):
        b = arr.shape[0]
        pred = np.zeros((b, 2, 7), dtype=np.float32)
        # class 0 ("person") score 0.5 -> passes conf[0] = 0.3
        pred[:, 0] = [160.0, 160.0, 80.0, 80.0, 1.0, 0.5, 0.0]
        # class 1 ("car") score 0.5 -> fails conf["*"] = 0.9
        pred[:, 1] = [80.0, 80.0, 40.0, 40.0, 1.0, 0.0, 0.5]
        return [pred]

    sess = _FakeSession(fake_forward, output_names=["pred"])
    stage = OnnxStage(
        session=sess,
        input_format="rgb_float01_nchw",
        output_format="yolo_xywh_obj_cls",
        num_classes=2,
    )
    pipe = Pipeline(
        Letterbox(size=320, stride=32, pad_value=114),
        stage,
        YoloNMS(),
        class_names=["person", "car"],
        conf={0: 0.3, "*": 0.9},
        iou=0.45,
        model_name="yolov5s",
    )
    manifest = serialize_pipeline_manifest(pipe, model_name="yolov5s")
    write_manifest(manifest, tmp_path)

    loaded = load_bundle(tmp_path, _session=sess)
    assert loaded.conf == {0: 0.3, "*": 0.9}

    img = np.full((320, 320, 3), 120, dtype=np.uint8)
    det = loaded(img)
    assert len(det) == 1
    assert det.labels() == ["person"]


def _write_bundle(tmp_path, *, size=64, num_classes=2):
    from odii.runtime.bundle import MANIFEST_NAME, SCHEMA_VERSION

    (tmp_path / "model.onnx").write_bytes(b"fake-onnx")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "model_name": "yolov7-tiny",
        "onnx_filename": "model.onnx",
        "onnx_sha256": None,
        "model": {
            "input_format": "rgb_float01_nchw",
            "output_format": "yolo_xywh_obj_cls",
            "num_classes": num_classes,
        },
        "pre": {"type": "Letterbox", "size": size, "stride": 32, "pad_value": 114},
        "post": {"type": "YoloNMS", "agnostic": True, "round_boxes": False, "merger": "nms"},
        "pre_hooks": [],
        "quality_gate": None,
        "post_filters": [],
        "classes": None,
        "exclude_classes": None,
        "conf": 0.4,
        "iou": 0.5,
        "class_names": ["cat", "dog"],
        "partial": False,
        "omitted_hooks": [],
    }
    (tmp_path / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path


def _bundle_session(num_classes=2):
    return _FakeSession([np.zeros((1, 1, 5 + num_classes), dtype=np.float32)])


def test_bundle_conf_replaces_manifest_value(tmp_path):
    bundle = _write_bundle(tmp_path)
    assert odii.load(bundle, _session=_bundle_session(), conf=0.25).conf == 0.25
    assert odii.load(bundle, _session=_bundle_session(), conf={"cat": 0.6}).conf == {"cat": 0.6}
    assert odii.load(bundle, _session=_bundle_session()).conf == 0.4


def test_bundle_conf_must_be_a_score(tmp_path):
    bundle = _write_bundle(tmp_path)
    for bad in (1.5, -0.1, "0.3", True):
        with pytest.raises(ValueError, match="conf must be"):
            odii.load(bundle, _session=_bundle_session(), conf=bad)


def test_bundle_iou_replaces_manifest_value(tmp_path):
    bundle = _write_bundle(tmp_path)
    assert odii.load(bundle, _session=_bundle_session(), iou=0.7).iou == 0.7
    with pytest.raises(ValueError, match="iou must be"):
        odii.load(bundle, _session=_bundle_session(), iou=45)


def test_bundle_class_names_replace_manifest_names(tmp_path):
    bundle = _write_bundle(tmp_path)
    det = odii.load(bundle, _session=_bundle_session(), class_names=["fox", "owl"])
    assert det.class_names == ["fox", "owl"]
    names = tmp_path / "names.txt"
    names.write_text("fox\nowl\n", encoding="utf-8")
    det = odii.load(bundle, _session=_bundle_session(), class_names=names)
    assert det.class_names == ["fox", "owl"]


def test_bundle_class_names_count_must_match_model(tmp_path):
    bundle = _write_bundle(tmp_path)
    with pytest.raises(ValueError, match="2 classes"):
        odii.load(bundle, _session=_bundle_session(), class_names=["a", "b", "c"])


def test_bundle_size_must_match_its_input_size(tmp_path):
    bundle = _write_bundle(tmp_path, size=64)
    assert odii.load(bundle, _session=_bundle_session(), size=64).class_names == ["cat", "dog"]
    with pytest.raises(ValueError, match="input size 64x64"):
        odii.load(bundle, _session=_bundle_session(), size=640)


def test_bundle_dtype_and_fixed_size_raise(tmp_path):
    bundle = _write_bundle(tmp_path)
    with pytest.raises(ValueError, match="don't apply to an ODII bundle"):
        odii.load(bundle, _session=_bundle_session(), dtype="fp16")
    with pytest.raises(ValueError, match="don't apply to an ODII bundle"):
        odii.load(bundle, _session=_bundle_session(), fixed_size=True)


def test_bundle_device_selects_providers(tmp_path, monkeypatch):
    seen = {}

    def _fake_load_bundle(path, *, providers=None, provenance=False, _session=None):
        seen["providers"] = providers
        return object()

    monkeypatch.setattr(bundle_mod, "load_bundle", _fake_load_bundle)
    bundle = _write_bundle(tmp_path)
    cases = {
        "auto": None,
        "cpu": ["CPUExecutionProvider"],
        "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "cuda:1": [("CUDAExecutionProvider", {"device_id": 1}), "CPUExecutionProvider"],
        "mps": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    }
    for device, expected in cases.items():
        odii.load(bundle, device=device)
        assert seen["providers"] == expected, device

    odii.load(bundle, device="cpu", providers=["CUDAExecutionProvider"])
    assert seen["providers"] == ["CUDAExecutionProvider"]

    with pytest.raises(ValueError, match="doesn't apply to an ODII bundle"):
        odii.load(bundle, device="tpu")


def test_fasterrcnn_manifest_roundtrip(tmp_path):
    from odii.models.fasterrcnn import FasterRCNNPostprocessor, ShortestEdgeResize

    pre = ShortestEdgeResize(800, 1333)
    pre.size = 400
    post = FasterRCNNPostprocessor(2, class_ids=[1, 3], max_dets=7)
    session = _FakeSession([np.zeros((1, 0, 4)), np.zeros((1, 0, 4, 4))])
    stage = bundle_mod.OnnxStage(None, session=session, input_format=pre.output_format,
                                 output_format=post.input_format, num_classes=2)
    manifest = bundle_mod.serialize_pipeline_manifest(
        Pipeline(pre, stage, post, class_names=["a", "b"]))
    assert manifest["default_providers"] == ["CPUExecutionProvider"]
    bundle_mod.write_manifest(manifest, tmp_path)
    loaded = bundle_mod.load_bundle(tmp_path, _session=session)

    assert (loaded.pre.size, loaded.pre.max_size, loaded.pre.stride) == (400, 666.5, 32)
    assert (loaded.post.num_classes, loaded.post.class_ids, loaded.post.max_dets) == (
        2, [1, 3], 7)
    image = np.random.default_rng(0).integers(0, 256, (301, 977, 3), np.uint8)
    (x, meta), (y, other) = pre(image), loaded.pre(image)
    assert np.array_equal(x, y) and meta == other
    # max_size keeps following size, exactly as before the round trip
    for size in (333, 800, 1001):
        pre.size = loaded.pre.size = size
        assert loaded.pre.max_size == pre.max_size == 1333 * size / 800
