"""Tests for the zero-dependency stdlib HTTP inference worker (odii.runtime.serve)."""

from __future__ import annotations

import subprocess
import sys
import threading
import time

import cv2
import httpx
import numpy as np
import pytest

from odii.detections import Detections


def _make_jpeg_bytes(height: int = 32, width: int = 32, color: tuple[int, int, int] = (20, 120, 220)) -> bytes:
    img = np.full((height, width, 3), color, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class _FakeDetector:
    """Minimal detector matching odii.stages.Detector with optional warmup hook."""

    def __init__(self, *, conf: float = 0.25, iou: float = 0.45, runtime: str = "onnx") -> None:
        self.class_names = ["person", "car"]
        self.conf = conf
        self.iou = iou
        self.runtime = runtime
        self.calls: list[dict] = []
        self.warmup_calls = 0

    def warmup(self) -> None:
        self.warmup_calls += 1

    def __call__(self, source, conf: float | None = None, iou: float | None = None) -> Detections:
        eff_conf = self.conf if conf is None else conf
        eff_iou = self.iou if iou is None else iou
        self.calls.append({"shape": source.shape, "conf": conf, "iou": iou})

        boxes = np.array([[1.0, 2.0, 10.0, 12.0], [5.0, 6.0, 20.0, 22.0]], dtype=np.float32)
        scores = np.array([0.98, 0.50], dtype=np.float32)
        class_ids = np.array([0, 1], dtype=np.int64)
        mask = scores >= eff_conf
        return Detections(
            xyxy=boxes[mask],
            scores=scores[mask],
            class_ids=class_ids[mask],
            class_names=self.class_names,
            meta={"eff_iou": eff_iou},
        )


def test_exports_and_torch_free() -> None:
    from odii.runtime import InferenceServer, serve

    assert InferenceServer is not None
    assert callable(serve)

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, odii.runtime.serve; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_max_concurrency_validation() -> None:
    from odii.runtime.serve import InferenceServer

    det = _FakeDetector()
    with pytest.raises(ValueError, match="max_concurrency"):
        InferenceServer(det, port=0, max_concurrency=0)


def test_health_ready_transitions_and_slow_warmup() -> None:
    from odii.runtime.serve import InferenceServer

    warmup_started = threading.Event()
    allow_finish = threading.Event()

    class _SlowWarmupDetector(_FakeDetector):
        def warmup(self) -> None:
            warmup_started.set()
            allow_finish.wait(timeout=5.0)
            super().warmup()

    det = _SlowWarmupDetector()
    server = InferenceServer(det, host="127.0.0.1", port=0, warmup=True)

    starter = threading.Thread(target=server.start, daemon=True)
    starter.start()
    try:
        assert warmup_started.wait(timeout=5.0)
        assert not server.ready
        r = httpx.get(f"{server.url}/health", timeout=2.0)
        assert r.status_code == 503
        assert r.json() == {"status": "starting", "ready": False}

        allow_finish.set()
        starter.join(timeout=5.0)
        assert server.ready
        assert det.warmup_calls == 1

        r = httpx.get(f"{server.url}/health", timeout=2.0)
        assert r.status_code == 200
        assert r.json() == {"status": "ok", "ready": True}

        # Direct toggle back to not ready returns 503
        server.ready = False
        r = httpx.get(f"{server.url}/health", timeout=2.0)
        assert r.status_code == 503
        assert r.json() == {"status": "starting", "ready": False}
    finally:
        allow_finish.set()
        starter.join(timeout=5.0)
        server.shutdown()


def test_info_and_predict_endpoints() -> None:
    from odii.runtime.serve import InferenceServer

    det = _FakeDetector()
    jpg = _make_jpeg_bytes()

    with InferenceServer(
        det,
        host="127.0.0.1",
        port=0,
        warmup=True,
        info={"bundle_version": "1.0", "model_name": "demo"},
    ) as server:
        # GET /info
        r_info = httpx.get(f"{server.url}/info", timeout=2.0)
        assert r_info.status_code == 200
        data = r_info.json()
        assert data["class_names"] == ["person", "car"]
        assert data["runtime"] == "onnx"
        assert data["conf"] == 0.25
        assert data["iou"] == 0.45
        assert data["bundle_version"] == "1.0"
        assert data["model_name"] == "demo"

        # POST /predict with raw JPEG bytes
        r_pred = httpx.post(
            f"{server.url}/predict",
            content=jpg,
            headers={"Content-Type": "image/jpeg"},
            timeout=2.0,
        )
        assert r_pred.status_code == 200
        assert r_pred.headers["content-type"].startswith("application/json")
        pred = r_pred.json()
        assert len(pred["boxes"]) == 2
        assert pred["class_names"] == ["person", "car"]
        assert pred["scores"] == pytest.approx([0.98, 0.50], abs=1e-5)
        assert det.calls[-1]["conf"] is None
        assert det.calls[-1]["iou"] is None

        # POST /predict?conf=0.95&iou=0.3 filters detections
        r_filt = httpx.post(
            f"{server.url}/predict?conf=0.95&iou=0.3",
            content=jpg,
            headers={"Content-Type": "application/octet-stream"},
            timeout=2.0,
        )
        assert r_filt.status_code == 200
        filt = r_filt.json()
        assert len(filt["boxes"]) == 1
        assert filt["class_names"] == ["person"]
        assert filt["meta"]["eff_iou"] == pytest.approx(0.3)

        # POST /predict?annotate=true returns valid image/jpeg bytes
        r_ann = httpx.post(
            f"{server.url}/predict?annotate=true",
            content=jpg,
            headers={"Content-Type": "image/jpeg"},
            timeout=2.0,
        )
        assert r_ann.status_code == 200
        assert r_ann.headers["content-type"].startswith("image/jpeg")
        decoded = cv2.imdecode(np.frombuffer(r_ann.content, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None
        assert decoded.shape == (32, 32, 3)

        # POST /predict with multipart/form-data
        r_mp = httpx.post(
            f"{server.url}/predict?conf=0.6",
            files={"file": ("test.jpg", jpg, "image/jpeg")},
            timeout=2.0,
        )
        assert r_mp.status_code == 200
        mp_data = r_mp.json()
        assert len(mp_data["boxes"]) == 1
        assert mp_data["class_names"] == ["person"]

        # Error cases: empty body, corrupt bytes, invalid query param, unknown path
        assert httpx.post(f"{server.url}/predict", content=b"", timeout=2.0).status_code == 400
        assert (
            httpx.post(
                f"{server.url}/predict",
                content=b"not-a-valid-image",
                headers={"Content-Type": "image/jpeg"},
                timeout=2.0,
            ).status_code
            == 400
        )
        assert (
            httpx.post(
                f"{server.url}/predict?conf=notanumber",
                content=jpg,
                headers={"Content-Type": "image/jpeg"},
                timeout=2.0,
            ).status_code
            == 400
        )
        assert httpx.get(f"{server.url}/does-not-exist", timeout=2.0).status_code == 404


def test_concurrency_is_bounded_by_semaphore() -> None:
    from odii.runtime.serve import InferenceServer

    lock = threading.Lock()
    state = {"active": 0, "peak": 0}

    class _ConcurrentDetector(_FakeDetector):
        def __call__(self, source, conf: float | None = None, iou: float | None = None) -> Detections:
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            try:
                time.sleep(0.08)
                return super().__call__(source, conf=conf, iou=iou)
            finally:
                with lock:
                    state["active"] -= 1

    jpg = _make_jpeg_bytes()
    with InferenceServer(_ConcurrentDetector(), host="127.0.0.1", port=0, max_concurrency=2, warmup=False) as server:
        def _send() -> int:
            return httpx.post(
                f"{server.url}/predict",
                content=jpg,
                headers={"Content-Type": "image/jpeg"},
                timeout=5.0,
            ).status_code

        threads = [threading.Thread(target=_send) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

    assert state["peak"] <= 2
    assert state["peak"] >= 1
