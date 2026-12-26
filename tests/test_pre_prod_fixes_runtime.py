"""Regression tests for pre-production runtime, enhancer, stream, compare, and tracking fixes."""

from __future__ import annotations

import io
import json
import struct
import threading
import time
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from loguru import logger

from odii.detections import Detections
from odii.enhancers._chain import _is_spatial, lift_spatial
from odii.enhancers.ensemble import EnsemblePipeline
from odii.enhancers.tiled import TiledPipeline
from odii.enhancers.tta import TTAPipeline
from odii.eval.compare import _export, _split_options, to_markdown
from odii.eval.dataset import EvalDataset, EvalImage
from odii.io.stream import _redact_source, stream
from odii.pipeline import Pipeline
from odii.pre import InputQualityGate, Windowing
from odii.runtime.bundle import load_bundle
from odii.runtime.onnx import OnnxStage
from odii.runtime.serve import (
    InferenceServer,
    _build_handler,
    _ClientError,
    _decode_image,
    _parse_float_param,
    _parse_multipart_image,
    _ThreadingHTTPServer,
)
from odii.runtime.serve import _display_image as _serve_display_image
from odii.stages import ModelStage, Postprocessor, PreprocessMeta, Preprocessor
from odii.tracking._camera import CameraMotion
from odii.tracking.run import _display_image as _track_display_image


class _SpyWindowing(Windowing):
    def __init__(self) -> None:
        super().__init__(mode="level_width", level=1000.0, width=2000.0)
        self.calls = 0

    def __call__(self, image: np.ndarray) -> np.ndarray:
        self.calls += 1
        return np.zeros((*image.shape[:2], 3), dtype=np.uint8)


class _DummyPre(Preprocessor):
    output_format = "dummy_in"

    def __call__(self, image, device=None):
        h, w = image.shape[:2]
        return np.zeros((1, 3, h, w), dtype=np.float32), PreprocessMeta((h, w), (h, w))


class _DummyModel(ModelStage):
    input_format = "dummy_in"
    output_format = "dummy_out"
    is_torch = False

    def __init__(self) -> None:
        super().__init__(module=None)

    def __call__(self, x):
        return x


class _DummyPost(Postprocessor):
    input_format = "dummy_out"

    def __call__(self, raw, meta, conf, iou):
        return Detections.empty(["obj"])


def _minimal_png_header(width: int, height: int) -> bytes:
    """Create a tiny PNG with an IHDR declaring ``width`` x ``height`` (no huge allocation)."""
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr_chunk = (
        struct.pack(">I", len(ihdr))
        + b"IHDR"
        + ihdr
        + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr) & 0xFFFFFFFF)
    )
    iend_chunk = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", zlib.crc32(b"IEND") & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + ihdr_chunk + iend_chunk


# -- 1. onnx.py -------------------------------------------------------------------------


def test_onnx_concurrent_runtime_fallback_builds_cpu_once(tmp_path, monkeypatch):
    created = 0
    created_lock = threading.Lock()
    entered = threading.Barrier(4)

    class _Session:
        def __init__(self, path, providers):
            nonlocal created
            self.providers = list(providers)
            if self.providers == ["CPUExecutionProvider"]:
                time.sleep(0.02)
                with created_lock:
                    created += 1

        def get_inputs(self):
            return [SimpleNamespace(name="images", type="tensor(float)")]

        def get_outputs(self):
            return [SimpleNamespace(name="out")]

        def run(self, names, feed):
            if self.providers[0] == "CoreMLExecutionProvider":
                entered.wait(timeout=5.0)
                raise RuntimeError("boom")
            return [feed["images"] + 1]

    fake_ort = SimpleNamespace(
        InferenceSession=_Session,
        get_available_providers=lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setitem(__import__("sys").modules, "onnxruntime", fake_ort)
    model_path = tmp_path / "m.onnx"
    model_path.write_bytes(b"x")
    stage = OnnxStage(model_path)

    errors: list[BaseException] = []
    results: list[np.ndarray] = []
    res_lock = threading.Lock()

    def worker():
        try:
            out = stage(np.zeros((1, 3, 2, 2), np.float32))
            with res_lock:
                results.append(out)
        except BaseException as exc:  # noqa: BLE001
            with res_lock:
                errors.append(exc)

    def run_all():
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    with pytest.warns(RuntimeWarning, match="falling back"):
        run_all()

    assert not errors
    assert len(results) == 4
    assert all(float(r.max()) == 1.0 for r in results)
    assert created == 1
    assert stage.session.providers == ["CPUExecutionProvider"]


# -- 2. serve.py ------------------------------------------------------------------------


def test_serve_rejects_oversized_image_before_cv2_imdecode():
    huge_png = _minimal_png_header(10000, 5000)  # 50 MP > 40 MP cap
    with patch("cv2.imdecode") as spy_decode:
        with pytest.raises(_ClientError) as exc_info:
            _decode_image(None, huge_png)
        assert exc_info.value.status == 400
        spy_decode.assert_not_called()


def test_serve_rejects_non_finite_and_out_of_range_params():
    for bad in ("nan", "inf", "-inf", "-0.01", "1.01"):
        with pytest.raises(ValueError, match="finite"):
            _parse_float_param({"conf": [bad]}, "conf")
    assert _parse_float_param({"conf": ["0.0"]}, "conf") == 0.0
    assert _parse_float_param({"iou": ["1.0"]}, "iou") == 1.0


@pytest.mark.parametrize("bad_timeout", [0, -1.0, float("nan"), float("inf"), float("-inf"), True])
def test_serve_validates_read_timeout(bad_timeout):
    with pytest.raises(ValueError, match="read_timeout"):
        InferenceServer(lambda img: Detections.empty(), read_timeout=bad_timeout)


def test_serve_rejects_non_latin1_multipart_content_type():
    with pytest.raises(_ClientError) as exc_info:
        _parse_multipart_image("multipart/form-data; boundary=üñîçøð€", b"body")
    assert exc_info.value.status == 400


def test_serve_rejects_truncated_body():
    wrapper = InferenceServer(lambda img: Detections.empty(), host="127.0.0.1", port=0, warmup=False)
    handler_cls = _build_handler(wrapper)
    h = handler_cls.__new__(handler_cls)
    chunks = iter([b"short", b""])
    h.rfile = SimpleNamespace(read1=lambda _n: next(chunks, b""))
    h.connection = SimpleNamespace(settimeout=lambda _t: None)
    with pytest.raises(_ClientError) as exc_info:
        h._read_body(100)
    assert exc_info.value.status == 400
    assert "Truncated" in str(exc_info.value)


def test_serve_bounds_active_connections():
    entered = threading.Event()
    release = threading.Event()
    sent: list[bytes] = []
    shutdown_calls: list[object] = []

    class _FakeReq:
        def sendall(self, data: bytes) -> None:
            sent.append(data)

    server = _ThreadingHTTPServer.__new__(_ThreadingHTTPServer)
    server._conn_slots = threading.BoundedSemaphore(1)
    server.daemon_threads = True
    server.block_on_close = False
    server.RequestHandlerClass = lambda *a, **kw: None
    server.shutdown_request = shutdown_calls.append
    server.close_request = lambda req: None

    def slow_finish(_req, _addr):
        entered.set()
        release.wait(timeout=5.0)

    server.finish_request = slow_finish
    server.handle_error = lambda _req, _addr: None

    req1, req2, req3 = _FakeReq(), _FakeReq(), _FakeReq()
    server.process_request(req1, ("127.0.0.1", 1))
    assert entered.wait(timeout=5.0)

    # Second concurrent request is rejected immediately with 503.
    server.process_request(req2, ("127.0.0.1", 2))
    assert len(sent) == 1 and sent[0].startswith(b"HTTP/1.1 503 ")
    assert req2 in shutdown_calls

    release.set()
    # Wait briefly for the worker thread to release its semaphore slot.
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if server._conn_slots.acquire(blocking=False):
            server._conn_slots.release()
            break
        time.sleep(0.01)

    entered.clear()
    server.process_request(req3, ("127.0.0.1", 3))
    assert entered.wait(timeout=5.0)


def test_serve_send_bytes_handles_connection_error():
    wrapper = InferenceServer(lambda img: Detections.empty(), host="127.0.0.1", port=0, warmup=False)
    handler_cls = _build_handler(wrapper)
    h = handler_cls.__new__(handler_cls)
    h.close_connection = False
    h.send_response = lambda status: None
    h.send_header = lambda k, v: None
    h.end_headers = lambda: None
    h.wfile = SimpleNamespace(write=lambda data: (_ for _ in ()).throw(BrokenPipeError()))
    h._send_bytes(200, "application/json", b"{}")
    assert h.close_connection is True


def test_display_image_unwraps_nested_enhancers_in_serve_and_tracking():
    spy = _SpyWindowing()
    pipe = Pipeline(_DummyPre(), _DummyModel(), _DummyPost(), class_names=["obj"], pre_hooks=[spy])
    wrapped = TiledPipeline(TTAPipeline(pipe), tile_size=32)
    img = np.zeros((16, 16), dtype=np.int16)

    out_serve = _serve_display_image(wrapped, img)
    assert out_serve.dtype == np.uint8 and out_serve.shape == (16, 16, 3)
    assert spy.calls == 1

    out_track = _track_display_image(wrapped, img)
    assert out_track.dtype == np.uint8 and out_track.shape == (16, 16, 3)
    assert spy.calls == 2


# -- 3. bundle.py -----------------------------------------------------------------------


def _make_detr_bundle(root: Path, onnx_bytes: bytes, input_format: str = "detr_rgb_imagenet_nchw"):
    root.mkdir(parents=True, exist_ok=True)
    (root / "model.onnx").write_bytes(onnx_bytes)
    manifest = {
        "schema_version": 1,
        "model_name": None,
        "onnx_filename": "model.onnx",
        "model": {
            "input_format": input_format,
            "output_format": "detr_logits_cxcywh",
            "num_classes": 1,
        },
        "pre": {"type": "DetrPreprocessor", "size": [32, 32], "normalize": True, "resize": "linear"},
        "post": {"type": "DetrPostprocessor", "num_classes": 1},
        "pre_hooks": [],
        "quality_gate": None,
        "post_filters": [],
        "classes": None,
        "exclude_classes": None,
        "conf": 0.5,
        "iou": 0.45,
        "class_names": ["a"],
        "partial": False,
        "omitted_hooks": [],
        "default_providers": ["CPUExecutionProvider"],
    }
    (root / "odii.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _fake_ort_with(available):
    class SessionOptions:
        def add_free_dimension_override_by_name(self, name, value):
            pass

    class Session:
        def __init__(self, path, sess_options=None, providers=None):
            self.providers = list(providers)

        def get_inputs(self):
            return [SimpleNamespace(name="images", type="tensor(float)")]

        def get_outputs(self):
            return [SimpleNamespace(name="logits"), SimpleNamespace(name="boxes")]

    return SimpleNamespace(
        InferenceSession=Session,
        SessionOptions=SessionOptions,
        get_available_providers=lambda: list(available),
        __version__="1.23.2",
    )


def _tiny_onnx_bytes(elem_type_name: str) -> bytes:
    pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    dtype = TensorProto.FLOAT16 if elem_type_name == "fp16" else TensorProto.FLOAT
    np_dtype = np.float16 if elem_type_name == "fp16" else np.float32
    inp = helper.make_tensor_value_info("images", dtype, [1, 3, 2, 2])
    out = helper.make_tensor_value_info("out", dtype, [1, 3, 2, 2])
    init = helper.make_tensor("scale", dtype, [], np.array([1.0], dtype=np_dtype).tolist())
    node = helper.make_node("Mul", ["images", "scale"], ["out"])
    graph = helper.make_graph([node], "g", [inp], [out], initializer=[init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    buf = io.BytesIO()
    buf.write(model.SerializeToString())
    return buf.getvalue()


def test_bundle_cuda_host_ignores_detr_cpu_default(tmp_path, monkeypatch):
    monkeypatch.setitem(
        __import__("sys").modules,
        "onnxruntime",
        _fake_ort_with(["CUDAExecutionProvider", "CPUExecutionProvider"]),
    )
    root = _make_detr_bundle(tmp_path / "b", b"tiny-bytes")
    loaded = load_bundle(root)
    assert loaded.model.session.providers[0] == "CUDAExecutionProvider"


def test_bundle_small_fp32_rfdetr_uses_coreml_while_fp16_stays_cpu(tmp_path, monkeypatch):
    monkeypatch.setitem(
        __import__("sys").modules,
        "onnxruntime",
        _fake_ort_with(["CoreMLExecutionProvider", "CPUExecutionProvider"]),
    )
    fp32_root = _make_detr_bundle(tmp_path / "fp32", _tiny_onnx_bytes("fp32"))
    fp32_loaded = load_bundle(fp32_root)
    first_fp32 = fp32_loaded.model.session.providers[0]
    assert (first_fp32[0] if isinstance(first_fp32, tuple) else first_fp32) == "CoreMLExecutionProvider"

    fp16_root = _make_detr_bundle(tmp_path / "fp16", _tiny_onnx_bytes("fp16"))
    fp16_loaded = load_bundle(fp16_root)
    assert fp16_loaded.model.session.providers == ["CPUExecutionProvider"]


# -- 4. enhancers/_chain.py -------------------------------------------------------------


def test_chain_is_spatial_and_lifts_quality_gate():
    gate = InputQualityGate(min_blur=10.0, action="reject")
    pipe = Pipeline(_DummyPre(), _DummyModel(), _DummyPost(), class_names=["obj"], quality_gate=gate)
    assert _is_spatial(pipe) is True

    view_det, frame = lift_spatial(TTAPipeline(pipe))
    assert frame is pipe
    assert view_det.detector.quality_gate is None


# -- 5. enhancers/ensemble.py -----------------------------------------------------------


def test_ensemble_gates_batch_size_and_protects_class_mutation():
    class _NoBatchDet:
        class_names = ("cat",)

        def __call__(self, image, conf=None, iou=None):
            return Detections([[0, 0, 10, 10]], [0.9], [0], ["cat"])

    class _WithBatchDet:
        class_names = ("dog",)

        def __init__(self) -> None:
            self.seen_batch: list[int | None] = []

        def __call__(self, image, conf=None, iou=None, batch_size=None):
            self.seen_batch.append(batch_size)
            return Detections([[0, 0, 10, 10]], [0.8], [0], ["dog"])

    b_det = _WithBatchDet()
    ens = EnsemblePipeline([_NoBatchDet(), b_det])
    ens(np.zeros((16, 16, 3), np.uint8), batch_size=3)
    assert b_det.seen_batch == [3]

    # Concurrent dynamic class discovery stays consistent under lock.
    class _DynamicDet:
        class_names = ()

        def __init__(self) -> None:
            self._lock = threading.Lock()
            self._n = 0

        def __call__(self, image, conf=None, iou=None):
            with self._lock:
                self._n += 1
                name = f"cls_{self._n}"
            return Detections([[0, 0, 5, 5]], [0.9], [0], [name])

    dyn = EnsemblePipeline([_DynamicDet()])
    errors: list[BaseException] = []

    def run_many():
        try:
            for _ in range(30):
                d = dyn(np.zeros((16, 16, 3), np.uint8))
                assert len(d) <= 1
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=run_many) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert not errors
    assert len(dyn.class_names) == len(dyn._name_to_id) == 120


# -- 6. io/stream.py --------------------------------------------------------------------


def test_stream_redacts_url_userinfo_and_warns_on_exhausted_reconnects():
    raw_url = "rtsp://admin:s3cr3t@192.0.2.1:554/live"
    assert _redact_source(raw_url) == "rtsp://***@192.0.2.1:554/live"
    assert _redact_source("rtsp://192.0.2.1:554/live") == "rtsp://192.0.2.1:554/live"

    seen_urls: list[str] = []

    class _OneFrameCap:
        def __init__(self, src):
            seen_urls.append(src)
            self._sent = False

        def isOpened(self):
            return True

        def read(self):
            if not self._sent:
                self._sent = True
                return True, np.zeros((8, 8, 3), dtype=np.uint8)
            return False, None

        def release(self):
            pass

    with patch("cv2.VideoCapture", side_effect=_OneFrameCap):
        frames = list(stream(lambda img, **kw: Detections.empty(), raw_url, reconnect=False))
    assert seen_urls == [raw_url]
    assert frames[0].source == "rtsp://***@192.0.2.1:554/live"
    assert "s3cr3t" not in frames[0].source

    messages: list[str] = []
    sink_id = logger.add(messages.append, level="WARNING")
    try:
        class _ClosedCap:
            def isOpened(self):
                return False

            def release(self):
                pass

        with patch("cv2.VideoCapture", return_value=_ClosedCap()):
            out = list(
                stream(
                    lambda img, **kw: Detections.empty(),
                    raw_url,
                    reconnect=True,
                    max_reconnects=1,
                    reconnect_delay=0.0,
                )
            )
    finally:
        logger.remove(sink_id)

    assert out == []
    assert any("rtsp://***@192.0.2.1:554/live" in m for m in messages)
    assert all("s3cr3t" not in m for m in messages)


# -- 7. eval/compare.py -----------------------------------------------------------------


def test_compare_split_options_validation_and_markdown_escape():
    with pytest.raises(ValueError, match="repeated"):
        _split_options("m.pth,names=cat,names=dog")
    with pytest.raises(ValueError, match="positive whole number"):
        _split_options("m.pth,size=0")
    with pytest.raises(ValueError, match="positive whole number"):
        _split_options("m.pth,size=٥١٢")
    with pytest.raises(ValueError, match="positive whole number"):
        _split_options("m.pth,size=-1")

    doc = {
        "date": "2026-01-01",
        "env": {"cpu": "test"},
        "dataset": {"source": "ds", "images": 1, "objects": 0},
        "settings": {"conf": 0.5, "iou": 0.45, "runs": 1},
        "results": [
            {
                "model": "a|b",
                "version": "PyTorch",
                "runs_on": "CPU",
                "metrics": {"AP": 0.5},
                "ms": 1.2,
                "missing_classes": [],
            }
        ],
        "failed": [],
    }
    md = to_markdown(doc)
    assert r"| a\|b | PyTorch | CPU |" in md


def test_compare_export_falls_back_when_dataset_has_no_boxes(tmp_path, monkeypatch):
    empty_box_img = EvalImage(
        id=1,
        path=tmp_path / "img.jpg",
        width=16,
        height=16,
        boxes=np.zeros((0, 4), dtype=np.float32),
        class_ids=np.zeros((0,), dtype=np.int64),
        area=np.zeros((0,), dtype=np.float32),
        crowd=np.zeros((0,), dtype=bool),
    )
    ds = EvalDataset(source="ds", class_names=["obj"], images=[empty_box_img])
    seen: list[object] = []

    import importlib

    export_mod = importlib.import_module("odii.runtime.export")

    monkeypatch.setattr(export_mod, "export", lambda det, out, verify_images=None: seen.append(verify_images))
    _export(None, tmp_path / "bundle", ds)
    assert seen == [[str(tmp_path / "img.jpg")]]

    ds_empty = EvalDataset(source="ds", class_names=["obj"], images=[])
    _export(None, tmp_path / "bundle2", ds_empty)
    assert seen[-1] is None


# -- 8. tracking/_camera.py -------------------------------------------------------------


@pytest.mark.parametrize(
    "matrix, expect_none",
    [
        (np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]], dtype=np.float64), True),  # singular
        (np.array([[0.4, 0.0, 1.0], [0.0, 0.4, 2.0]], dtype=np.float64), True),  # too small
        (np.array([[2.5, 0.0, 1.0], [0.0, 2.5, 2.0]], dtype=np.float64), True),  # too large
        (np.array([[1.2, 0.0, 1.0], [0.0, 1.2, 2.0]], dtype=np.float64), False),  # valid
    ],
)
def test_camera_motion_rejects_degenerate_warp_scale(matrix, expect_none):
    cam = CameraMotion()
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    assert cam(img) is None  # seeds previous frame

    corners = np.arange(20, dtype=np.float32).reshape(10, 1, 2)
    status = np.ones((10, 1), dtype=np.uint8)
    inliers = np.ones((10, 1), dtype=np.uint8)

    with (
        patch("cv2.goodFeaturesToTrack", return_value=corners),
        patch("cv2.calcOpticalFlowPyrLK", return_value=(corners + 1.0, status, None)),
        patch("cv2.estimateAffinePartial2D", return_value=(matrix.copy(), inliers)),
    ):
        res = cam(img)

    assert (res is None) is expect_none
