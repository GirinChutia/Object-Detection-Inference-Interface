"""Tests for the zero-dependency stdlib HTTP inference worker (odii.runtime.serve)."""

from __future__ import annotations

import hashlib
import json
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


def _post(server, content: bytes, query: str = "", **headers):
    return httpx.post(f"{server.url}/predict{query}", content=content, headers=headers,
                      timeout=5.0)


def test_predict_says_which_model_answered(monkeypatch) -> None:
    from odii.runtime.serve import InferenceServer

    monkeypatch.setenv("ODII_BUILD", "abc1234")
    jpg = _make_jpeg_bytes()
    info = {"model_name": "helmets", "model_sha256": "f" * 64}
    with InferenceServer(_FakeDetector(), port=0, info=info) as server:
        first = _post(server, jpg, **{"X-Request-ID": "part-0042"})
        trace = first.json()["trace"]
        assert trace["request_id"] == "part-0042"
        assert trace["model_name"] == "helmets"
        assert trace["model_sha256"] == "f" * 64
        assert trace["build"] == "abc1234"
        assert "odii_version" in trace
        assert first.headers["x-odii-request-id"] == "part-0042"

        # an ID that could forge a log line or a header is replaced
        for bad in ("a b", "x" * 129, ""):
            made = _post(server, jpg, **{"X-Request-ID": bad}).json()["trace"]["request_id"]
            assert made != bad and len(made) == 32

        annotated = _post(server, jpg, "?annotate=1", **{"X-Request-ID": "part-0043"})
        assert annotated.headers["content-type"] == "image/jpeg"
        assert annotated.headers["x-odii-request-id"] == "part-0043"
        assert annotated.headers["x-odii-model-sha256"] == "f" * 64

        served = httpx.get(f"{server.url}/info", timeout=2.0).json()
        assert served["model_sha256"] == "f" * 64 and served["build"] == "abc1234"


def test_request_log_has_one_line_per_prediction(tmp_path) -> None:
    from odii.runtime.serve import InferenceServer

    log = tmp_path / "requests.jsonl"
    log.write_text('{"earlier": true}\n')
    jpg = _make_jpeg_bytes()
    with InferenceServer(_FakeDetector(), port=0, log_path=log) as server:
        _post(server, jpg, "?conf=0.9", **{"X-Request-ID": "part-1"})
        assert _post(server, b"not-an-image", **{"X-Request-ID": "part-2"}).status_code == 400

    earlier, ok, bad = (json.loads(line) for line in log.read_text().splitlines())
    assert earlier == {"earlier": True}
    assert ok["request_id"] == "part-1" and ok["status"] == 200 and ok["error"] is None
    assert ok["conf"] == 0.9 and ok["iou"] == 0.45
    assert ok["image_sha256"] == hashlib.sha256(jpg).hexdigest()
    assert ok["detections"]["class_names"] == ["person"]
    assert ok["latency_ms"] >= 0 and ok["time"].endswith("+00:00")
    assert bad["request_id"] == "part-2" and bad["status"] == 400
    assert bad["detections"] is None and bad["error"]


def test_a_log_that_cannot_be_opened_stops_the_server(tmp_path) -> None:
    from odii.runtime.serve import InferenceServer

    server = InferenceServer(_FakeDetector(), port=0, log_path=tmp_path / "no" / "log.jsonl")
    with pytest.raises(OSError):
        server.start()
    assert not server.ready


def test_a_failed_log_write_still_answers(tmp_path) -> None:
    from odii.runtime.serve import InferenceServer

    with InferenceServer(_FakeDetector(), port=0, log_path=tmp_path / "log.jsonl") as server:
        server._log_file.close()  # the disk went away
        assert _post(server, _make_jpeg_bytes()).status_code == 200


def _photo_jpeg() -> bytes:
    rng = np.random.default_rng(0)
    ok, buf = cv2.imencode(".jpg", rng.integers(0, 255, (240, 320, 3), dtype=np.uint8))
    assert ok
    return buf.tobytes()


def test_a_truncated_image_is_refused_not_answered() -> None:
    from odii.runtime.serve import InferenceServer

    jpg = _photo_jpeg()
    det = _FakeDetector()
    with InferenceServer(det, port=0, warmup=False) as server:
        assert _post(server, jpg).status_code == 200
        calls = len(det.calls)
        for fraction in (0.02, 0.1, 0.5, 0.9):
            cut = jpg[: int(len(jpg) * fraction)]
            assert _post(server, cut).status_code == 400, fraction
        assert len(det.calls) == calls  # the model never saw them


def test_info_lists_only_the_classes_that_can_be_returned() -> None:
    from odii.post.filters import ClassFilter
    from odii.runtime.serve import InferenceServer

    for attrs in ({"classes": ["car"]}, {"exclude_classes": [0]},
                  {"post_filters": (ClassFilter(exclude_classes=["person"]),)}):
        det = _FakeDetector()
        for name, value in attrs.items():
            setattr(det, name, value)
        with InferenceServer(det, port=0, warmup=False) as server:
            info = httpx.get(f"{server.url}/info", timeout=2.0).json()
        assert info["class_names"] == ["person", "car"]
        assert info["detectable_classes"] == ["car"], attrs


def test_shutdown_waits_to_log_and_answer_a_request_in_progress(tmp_path) -> None:
    from odii.runtime.serve import InferenceServer

    started, finish = threading.Event(), threading.Event()

    class _Slow(_FakeDetector):
        def __call__(self, source, conf=None, iou=None):
            started.set()
            finish.wait(timeout=5.0)
            return super().__call__(source, conf=conf, iou=iou)

    log = tmp_path / "log.jsonl"
    server = InferenceServer(_Slow(), port=0, warmup=False, log_path=log).start()
    answers: list[int] = []
    client = threading.Thread(
        target=lambda: answers.append(_post(server, _make_jpeg_bytes()).status_code))
    client.start()
    assert started.wait(timeout=5.0)
    stopper = threading.Thread(target=server.shutdown)
    stopper.start()
    time.sleep(1.0)
    assert stopper.is_alive()  # still waiting for the request
    finish.set()
    stopper.join(timeout=10.0)
    client.join(timeout=5.0)
    assert answers == [200]
    assert json.loads(log.read_text())["status"] == 200


@pytest.mark.parametrize("external", [False, True])
def test_model_hash_covers_data_kept_outside_an_onnx_file(tmp_path, external) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    from odii.weights import file_sha256, model_sha256

    weight = helper.make_tensor("w", TensorProto.FLOAT, [512], np.ones(512).tolist())
    graph = helper.make_graph(
        [helper.make_node("Add", ["x", "w"], ["y"])], "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [512])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [512])],
        initializer=[weight],
    )
    path = tmp_path / "m.onnx"
    model = helper.make_model(graph)
    # convert_to_raw_data fills raw_data, which is what gets moved out of the file
    weight = model.graph.initializer[0]
    weight.raw_data = np.ones(512, dtype=np.float32).tobytes()
    del weight.float_data[:]
    onnx.save_model(model, str(path), save_as_external_data=external, location="m.data",
                    size_threshold=0)
    before = model_sha256(path)
    if not external:
        assert before == file_sha256(path)
        return
    (tmp_path / "m.data").write_bytes(np.zeros(512, dtype=np.float32).tobytes())
    assert model_sha256(path) != before and before != file_sha256(path)


@pytest.mark.parametrize("size", [(7, 7), (5, 2000), (2000, 6), (1, 1)])
def test_a_very_small_image_is_not_taken_for_a_truncated_one(size) -> None:
    from odii.runtime.serve import InferenceServer

    with InferenceServer(_FakeDetector(), port=0, warmup=False) as server:
        assert _post(server, _make_jpeg_bytes(*size)).status_code == 200


def _onnx_pipeline(output: np.ndarray, names: list[str], **kwargs):
    from types import SimpleNamespace

    from odii.pipeline import Pipeline
    from odii.post.yolo_nms import YoloNMS
    from odii.pre.letterbox import Letterbox
    from odii.runtime.onnx import OnnxStage

    class _Session:
        def get_inputs(self):
            return [SimpleNamespace(name="images", type="tensor(float)")]

        def get_outputs(self):
            return [SimpleNamespace(name="output")]

        def run(self, names, feed):
            return [output]

    stage = OnnxStage(session=_Session(), input_format="rgb_float01_nchw",
                      output_format="yolo_xywh_obj_cls", num_classes=2)
    return Pipeline(Letterbox(64), stage, YoloNMS(), class_names=names, **kwargs)


def test_a_model_that_returns_nan_is_an_error_not_an_empty_result() -> None:
    from odii.runtime.serve import InferenceServer

    for value, status in ((0.0, 200), (np.nan, 500)):
        det = _onnx_pipeline(np.full((1, 3, 7), value, dtype=np.float32), ["a", "b"])
        with InferenceServer(det, port=0, warmup=False) as server:
            assert _post(server, _make_jpeg_bytes()).status_code == status, value


def test_detectable_classes_looks_through_enhancers_and_stops_at_the_model() -> None:
    from odii.enhancers.tiled import tiled
    from odii.enhancers.tta import tta
    from odii.runtime.serve import _detectable_classes

    empty = np.zeros((1, 0, 7), dtype=np.float32)
    names = ["a", "b", "c"]  # one more than the model has
    plain = _onnx_pipeline(empty, names)
    assert _detectable_classes(plain, names) == ["a", "b"]
    filtered = _onnx_pipeline(empty, names, exclude_classes=["b"])
    for det in (filtered, tiled(filtered), tta(filtered)):
        assert _detectable_classes(det, names) == ["a"]
