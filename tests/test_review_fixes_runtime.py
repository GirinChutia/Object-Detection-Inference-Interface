"""Regression tests for code-review findings in serving and ONNX export."""

from __future__ import annotations

import socket
import threading
import time

import cv2
import httpx
import numpy as np
import pytest

import odii
from odii import Pipeline
from odii.detections import Detections
from odii.post import YoloNMS
from odii.pre import Letterbox, Windowing
from odii.runtime.serve import InferenceServer, _concurrency_safe
from odii.stages import ModelStage


class _Det:
    def __init__(self, delay=0.0, error=None):
        self.class_names = ["a"]
        self.delay, self.error = delay, error
        self.active = self.peak = 0
        self.lock = threading.Lock()

    def __call__(self, image, conf=None, iou=None):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(self.delay)
        with self.lock:
            self.active -= 1
        if self.error:
            raise RuntimeError(self.error)
        return Detections([[0, 0, 4, 4]], [0.9], [0], ["a"])


class _NpModel(ModelStage):
    is_torch = False

    def __init__(self):
        super().__init__(input_format="rgb_float01_nchw", output_format="yolo_xywh_obj_cls")
        self.counter = _Det(delay=0.1)

    def __call__(self, x):
        self.counter(x)
        return np.zeros((x.shape[0], 1, 6), np.float32)


def _jpg():
    return cv2.imencode(".jpg", np.zeros((16, 16, 3), np.uint8))[1].tobytes()


def _post(url, data=None, timeout=10.0):
    return httpx.post(f"{url}/predict", content=data or _jpg(), timeout=timeout)


def _parallel(url, n):
    codes: list[int] = []
    threads = [threading.Thread(target=lambda: codes.append(_post(url).status_code))
               for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    return codes


def _stalled_upload(server):
    sock = socket.create_connection(server.server_address, timeout=5.0)
    sock.sendall(b"POST /predict HTTP/1.1\r\nHost: x\r\nContent-Length: 100\r\n\r\nabc")
    return sock


# 5 -----------------------------------------------------------------------------


def test_slow_upload_times_out_without_holding_inference_slots():
    with InferenceServer(_Det(), port=0, max_concurrency=1, read_timeout=1.0) as server:
        sock = _stalled_upload(server)
        try:
            time.sleep(0.1)
            assert _post(server.url, timeout=0.8).status_code == 200
            assert httpx.get(f"{server.url}/health", timeout=0.8).status_code == 200
            assert b" 408 " in sock.recv(4096)
        finally:
            sock.close()


def test_trickling_upload_is_cut_off_by_total_deadline():
    with InferenceServer(_Det(), port=0, read_timeout=0.6) as server:
        sock = _stalled_upload(server)
        try:
            start = time.monotonic()
            sock.settimeout(0.2)
            reply = b""
            while not reply and time.monotonic() - start < 4.0:
                try:
                    sock.sendall(b"x")  # each recv succeeds, so a per-recv timeout never fires
                    reply = sock.recv(4096)
                except TimeoutError:
                    pass
            assert b" 408 " in reply
        finally:
            sock.close()


def test_pending_reads_are_bounded():
    with InferenceServer(_Det(), port=0, read_timeout=1.0, max_pending_reads=1) as server:
        sock = _stalled_upload(server)
        try:
            time.sleep(0.1)
            assert httpx.get(f"{server.url}/info", timeout=0.5).status_code == 200
            assert _post(server.url).status_code in (200, 503)
        finally:
            sock.close()


# 6 -----------------------------------------------------------------------------


def test_unknown_detectors_are_serialised_and_onnx_like_are_not():
    opaque = _Det(delay=0.05)
    with InferenceServer(opaque, port=0, max_concurrency=4) as server:
        assert _parallel(server.url, 4) == [200] * 4
    assert opaque.peak == 1

    model = _NpModel()
    pipe = Pipeline(Letterbox(32), model, YoloNMS(), class_names=["a"])
    assert _concurrency_safe(pipe) and _concurrency_safe(odii.tta(pipe))
    assert not _concurrency_safe(odii.ensemble([pipe, opaque]))
    with InferenceServer(pipe, port=0, max_concurrency=4, warmup=False) as server:
        assert _parallel(server.url, 4) == [200] * 4
    assert model.counter.peak > 1


def test_torch_pipeline_is_not_concurrency_safe():
    torch = pytest.importorskip("torch")
    pipe = Pipeline(Letterbox(32), torch.nn.Identity(), YoloNMS(), class_names=["a"], device="cpu")
    assert not _concurrency_safe(pipe)
    assert not _concurrency_safe(odii.tiled(pipe))


def test_detector_error_is_a_json_500_without_internals(caplog):
    with InferenceServer(_Det(error="secret /path"), port=0, warmup=False) as server:
        reply = _post(server.url)
    assert reply.status_code == 500
    assert "error" in reply.json() and "secret" not in reply.text
    assert "secret /path" in caplog.text


# 12 ----------------------------------------------------------------------------


def test_serve_16bit_upload():
    img = np.zeros((32, 32), np.uint16)
    img[4:12, 4:12] = 900
    png = cv2.imencode(".png", img)[1].tobytes()

    plain = Pipeline(Letterbox(32), _NpModel(), YoloNMS(), class_names=["a"])
    with InferenceServer(plain, port=0, warmup=False) as server:
        reply = _post(server.url, png)
    assert reply.status_code == 400 and "Windowing" in reply.json()["error"]

    seen = []

    class _Spy(Windowing):
        def __call__(self, image):
            seen.append((image.dtype, int(image.max())))
            return super().__call__(image)

    pipe = Pipeline(Letterbox(32), _NpModel(), YoloNMS(), class_names=["a"], pre_hooks=[_Spy()])
    with InferenceServer(pipe, port=0, warmup=False) as server:
        assert _post(server.url, png).status_code == 200
        annotated = httpx.post(f"{server.url}/predict?annotate=1", content=png, timeout=10.0)
    assert annotated.status_code == 200
    assert seen[0] == (np.uint16, 900)


# 14 ----------------------------------------------------------------------------


@pytest.mark.weights
@pytest.mark.parametrize("name, weight", [("yolov7", "yolov7.pt"), ("yolov3", "yolov3.weights")])
def test_export_after_running_on_accelerator(weights_dir, tmp_path, name, weight):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        pytest.skip("needs MPS or CUDA")

    kw = {"fixed_size": True, "trust": True} if name == "yolov7" else {}
    pipe = odii.load(name, weights=weights_dir / weight, device=device, **kw)
    pipe(np.zeros((480, 640, 3), np.uint8))  # fills the grid caches on the accelerator
    with pytest.warns(UserWarning):  # random verification image finds nothing
        out = odii.export(pipe, tmp_path / "bundle")
    assert (out / "model.onnx").is_file()
    pipe(np.zeros((480, 640, 3), np.uint8))  # the original still runs on its device
