"""Comprehensive unit/integration tests for the ODII Studio HTTP/SSE backend."""

from __future__ import annotations

import io
import json
import threading
import time
import zipfile
from pathlib import Path
from unittest.mock import patch

import cv2
import httpx
import numpy as np
import pytest

from odii import cli
from odii.detections import Detections
from odii.pipeline import Pipeline
from odii.stages import ModelStage, Postprocessor, PreprocessMeta, Preprocessor
from odii.ui import UIServer
from odii.ui.server import _safe_header_filename, _sanitize_origin


class _DummyPre(Preprocessor):
    output_format = "rgb_float01_nchw"
    fixed_size = True

    def __init__(self, size: int = 640) -> None:
        self.size = size

    def __call__(self, image, device=None):
        h, w = image.shape[:2]
        return (
            np.zeros((1, 3, self.size, self.size), dtype=np.float32),
            PreprocessMeta(
                orig_size=(h, w),
                input_size=(self.size, self.size),
                ratio=(self.size / max(w, 1), self.size / max(h, 1)),
                pad=(0.0, 0.0),
            ),
        )

    def pre_batch(self, images, device=None):
        xs, metas = zip(*(self(im, device) for im in images))
        return np.concatenate(xs, axis=0), list(metas)


class _DummyModel(ModelStage):
    def __init__(self, *, is_torch: bool = False, delay_s: float = 0.0) -> None:
        self.is_torch = is_torch
        self.dtype = "fp32"
        self.runtime_name = "mock-onnx" if not is_torch else "torch-fp32"
        self.input_format = "rgb_float01_nchw"
        self.output_format = "mock_dets"
        self.module = None
        self.delay_s = delay_s
        self.active = 0
        self.max_active = 0
        self._cnt_lock = threading.Lock()

    def to(self, device):
        return self

    def __call__(self, x):
        with self._cnt_lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self.delay_s:
                time.sleep(self.delay_s)
            b = x.shape[0]
            return np.zeros((b, 1), dtype=np.float32)
        finally:
            with self._cnt_lock:
                self.active -= 1


class _DummyPost(Postprocessor):
    input_format = "mock_dets"

    def __init__(self, boxes, scores, class_ids, names) -> None:
        self._boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        self._scores = np.asarray(scores, dtype=np.float32)
        self._class_ids = np.asarray(class_ids, dtype=np.int64)
        self._names = list(names)

    def __call__(self, raw, meta, conf, iou):
        h, w = meta.orig_size
        keep = self._scores >= conf
        boxes = self._boxes[keep].copy()
        if len(boxes):
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)
        return Detections(boxes, self._scores[keep], self._class_ids[keep], self._names)

    def post_batch(self, raw, metas, conf, iou):
        return [self(raw[i : i + 1], m, conf, iou) for i, m in enumerate(metas)]


def _make_fake_pipeline(
    *,
    boxes=None,
    scores=None,
    class_ids=None,
    names=None,
    is_torch: bool = False,
    delay_s: float = 0.0,
) -> Pipeline:
    if boxes is None:
        boxes = [[20, 30, 120, 150], [160, 40, 240, 140]]
    if scores is None:
        scores = [0.92, 0.42]
    if class_ids is None:
        class_ids = [0, 1]
    if names is None:
        names = ["person", "car", "dog"]
    model = _DummyModel(is_torch=is_torch, delay_s=delay_s)
    pipe = Pipeline(
        pre=_DummyPre(320),
        model=model,
        post=_DummyPost(boxes, scores, class_ids, names),
        class_names=names,
        conf=0.5,
        iou=0.45,
        model_name="fake-det",
    )
    return pipe


def _write_test_image(path: Path, width: int = 320, height: int = 240) -> Path:
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), img)
    assert ok
    return path


def _write_test_video(path: Path, frames: int = 4, width: int = 160, height: int = 120) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (width, height))
    assert writer.isOpened()
    for i in range(frames):
        frame = np.full((height, width, 3), (i * 40) % 255, dtype=np.uint8)
        cv2.rectangle(frame, (20, 20), (80, 90), (0, 200, 255), -1)
        writer.write(frame)
    writer.release()
    return path


def _encode_jpeg(width: int = 200, height: int = 160) -> bytes:
    img = np.full((height, width, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _write_yolov7(path: Path, classes: int) -> Path:
    """A checkpoint holding only the tensor that gives YOLOv7 and its class count away."""
    rows = 3 * (5 + classes)
    pickled = (
        "(dS'105.heads.0.head_conv.weight'\nctorch._utils\n_rebuild_tensor_v2\n"
        f"(NI0\n(I{rows}\nI1\nttRs."
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", pickled)
    return path


@pytest.fixture()
def studio(tmp_path: Path):
    samples = tmp_path / "samples"
    _write_test_image(samples / "crossing_shibuya.jpg", width=320, height=240)
    _write_test_video(samples / "clip.mp4", frames=4)

    weights = tmp_path / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    _write_yolov7(weights / "v7.pt", classes=80)
    _write_yolov7(weights / "helmets.pt", classes=3)
    (weights / "damaged.pt").write_bytes(b"fake-pt")
    (weights / "dental.onnx").write_bytes(b"fake-onnx")
    bundle = weights / "my_bundle"
    bundle.mkdir()
    (bundle / "odii.json").write_text('{"schema_version":1}', encoding="utf-8")
    (bundle / "model.onnx").write_bytes(b"bundle-onnx")

    with UIServer(
        host="127.0.0.1",
        port=0,
        root_dir=tmp_path,
        samples_dir=samples,
        weights_dir=weights,
        static_dir=tmp_path / "nonexistent_static",
    ) as server:
        yield server, tmp_path


def _client(url: str, timeout: float = 10.0) -> httpx.Client:
    return httpx.Client(base_url=url, timeout=timeout, trust_env=False)


def test_health_cors_and_fallback_html(studio):
    server, _ = studio
    with _client(server.url) as client:
        opt = client.options("/api/health")
        assert opt.status_code == 204
        assert "access-control-allow-origin" not in opt.headers

        r = client.get("/api/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert data["loaded_models"] == 0
        for key in ("torch", "onnx", "export", "detr", "eval", "ort_providers"):
            assert key in data["capabilities"]

        html = client.get("/")
        assert html.status_code == 200
        assert "ODII Studio API is running" in html.text


def test_static_serving_and_traversal_blocked(tmp_path: Path):
    static_dir = tmp_path / "static"
    (static_dir / "assets").mkdir(parents=True)
    (static_dir / "index.html").write_text("<html><body>OK</body></html>", encoding="utf-8")
    (static_dir / "assets" / "app.js").write_text("console.log('hi')", encoding="utf-8")
    secret = tmp_path / "secret.txt"
    secret.write_text("nope", encoding="utf-8")

    with (
        UIServer(host="127.0.0.1", port=0, static_dir=static_dir, root_dir=tmp_path) as server,
        _client(server.url, timeout=5.0) as client,
    ):
        assert client.get("/").text == "<html><body>OK</body></html>"
        js = client.get("/assets/app.js")
        assert js.status_code == 200
        assert "javascript" in js.headers["content-type"]
        assert client.get("/dashboard/predict").text == "<html><body>OK</body></html>"
        trav = client.get("/%2e%2e/secret.txt")
        assert trav.status_code == 404
        assert "nope" not in trav.text


def test_catalog_merges_voc_scores_and_local_files(studio):
    server, _ = studio
    with _client(server.url) as client:
        data = client.get("/api/catalog").json()
        models = {m["name"]: m for m in data["models"]}
        assert len(models) >= 20
        assert models["rfdetr-l"]["voc_ap"] == 76.8
        assert models["rfdetr-l"]["voc_ap50"] == 93.2
        assert models["rfdetr-l"]["nms"] == "none"
        assert models["rfdetr-l"]["auto_download"] is True
        assert models["rfdetr-l"]["supports_half"] is False
        assert models["dfine-n"]["supports_half"] is False
        assert models["yolox-s"]["nms"] == "class-agnostic"
        assert models["yolov3"]["voc_ap"] == 53.1
        assert models["yolov7"]["local_ready"] is True
        assert any(p.endswith("v7.pt") for p in models["yolov7"]["local_paths"])

        kinds = {f["name"]: f["kind"] for f in data["local_files"]}
        assert kinds["dental.onnx"] == "onnx"
        assert kinds["my_bundle"] == "bundle"
        assert kinds["v7.pt"] == "weights"

        # a model trained on other classes is listed, and doesn't stand in for the built-in one
        files = {f["name"]: f for f in data["local_files"]}
        assert files["helmets.pt"]["suggested_model"] == "yolov7"
        assert files["helmets.pt"]["needs"] == ["names"] and files["helmets.pt"]["num_classes"] == 3
        assert files["v7.pt"]["standard"] and not files["helmets.pt"]["standard"]
        assert [Path(p).name for p in models["yolov7"]["local_paths"]] == ["v7.pt"]
        assert "damaged" in files["damaged.pt"]["problem"]


FASTERRCNN_MODELS = {
    "fasterrcnn-r50": 800,
    "fasterrcnn-r50v2": 800,
    "fasterrcnn-mobilenet": 800,
    "fasterrcnn-mobilenet-320": 320,
}


def test_catalog_describes_faster_rcnn(studio):
    server, _ = studio
    with _client(server.url) as client:
        data = client.get("/api/catalog").json()
    models = {m["name"]: m for m in data["models"]}
    for name, size in FASTERRCNN_MODELS.items():
        model = models[name]
        assert model["family"] == "fasterrcnn"
        assert model["input_size"] == size
        assert model["nms"] == "per-class"
        assert model["supports_half"] is False
        assert model["auto_download"] is False
        assert model["default_weights"] is None
        assert model["weights_url"].startswith("https://download.pytorch.org/models/")
        for key in ("voc_ap", "voc_ap50", "voc_aps", "voc_apm", "voc_apl"):
            assert 0 < model[key] < 100
        assert model["voc_export_ap"] is None  # not measured


@pytest.mark.parametrize(
    "target", ["fasterrcnn-r50", "faster-rcnn-r50v2", "fasterrcnn_resnet50_fpn", "my_run.pth"]
)
def test_loaded_faster_rcnn_has_no_half(studio, target):
    class FasterRCNNPostprocessor:
        pass

    class Pre:
        size = 800

    class Model:
        is_torch = True

    class Detector:
        pre, post, model = Pre(), FasterRCNNPostprocessor(), Model()
        device = "cpu"

    server, _ = studio
    entry = server.state.register_model(Detector(), target=target, weights="w.pth")
    assert entry.supports_half is False
    assert entry.nms == "per-class"
    assert entry.input_size == 800


def test_models_load_list_delete_and_error_codes(studio):
    server, _ = studio
    fake = _make_fake_pipeline()
    with _client(server.url) as client:
        with patch("odii.load", return_value=fake):
            res = client.post("/api/models/load", json={"model": "yolov7", "weights": "v7.pt"})
        assert res.status_code == 200
        loaded = res.json()["model"]
        mid = loaded["id"]
        assert loaded["target"] == "yolov7"
        assert loaded["class_names"] == ["person", "car", "dog"]

        listed = client.get("/api/models").json()["models"]
        assert [m["id"] for m in listed] == [mid]

        deleted = client.delete(f"/api/models/{mid}")
        assert deleted.status_code == 200
        assert deleted.json() == {"deleted": True, "id": mid}
        assert client.delete(f"/api/models/{mid}").status_code == 404

        with patch(
            "odii.load",
            side_effect=ValueError(
                "v7.pt contains pickled Python objects. pass trust=True to odii.load"
            ),
        ):
            err = client.post("/api/models/load", json={"model": "yolov7", "weights": "v7.pt"})
        assert err.status_code == 400
        assert err.json()["code"] == "TRUST_REQUIRED"

        with patch("odii.load", side_effect=ImportError('needs transformers; pip install "pyodii[detr]"')):
            err2 = client.post("/api/models/load", json={"model": "rfdetr-s"})
        assert err2.status_code == 400
        assert err2.json()["code"] == "MISSING_EXTRA"

        with patch("odii.load", side_effect=FileNotFoundError("Weights file not found")):
            err3 = client.post("/api/models/load", json={"model": "yolov7", "weights": "x.pt"})
        assert err3.status_code == 404
        assert err3.json()["code"] == "NOT_FOUND"


def test_samples_upload_range_and_path_traversal(studio):
    server, _ = studio
    with _client(server.url) as client:
        samples = client.get("/api/samples").json()["samples"]
        by_name = {s["name"]: s for s in samples}
        assert "crossing_shibuya.jpg" in by_name
        assert "great for tiling" in by_name["crossing_shibuya.jpg"]["hint"]
        assert "clip.mp4" in by_name
        vid = by_name["clip.mp4"]
        assert vid["kind"] == "video"
        assert vid["width"] == 160 and vid["height"] == 120

        partial = client.get(vid["url"], headers={"Range": "bytes=0-31"})
        assert partial.status_code == 206
        assert partial.headers["content-range"].startswith("bytes 0-31/")
        assert len(partial.content) == 32

        bad_range = client.get(vid["url"], headers={"Range": "bytes=99999999-999999999"})
        assert bad_range.status_code == 416

        assert client.get("/api/samples/..%2F..%2Fetc%2Fpasswd").status_code == 404
        assert client.get("/api/media/..%2F..%2Fetc%2Fpasswd").status_code == 404

        jpeg = _encode_jpeg(180, 120)
        up = client.post(
            "/api/media/upload",
            files={"file": ("photo.jpg", io.BytesIO(jpeg), "image/jpeg")},
        )
        assert up.status_code == 200
        meta = up.json()
        assert meta["kind"] == "image"
        assert meta["width"] == 180 and meta["height"] == 120
        fetched = client.get(meta["url"])
        assert fetched.status_code == 200
        assert fetched.content == jpeg


def test_predict_enhancers_filters_and_no_mutation(studio):
    server, _ = studio
    pipe = _make_fake_pipeline()
    entry = server.state.register_model(pipe, target="yolov7", label="fake-v7")

    with _client(server.url, timeout=15.0) as client:
        sample = next(
            s for s in client.get("/api/samples").json()["samples"] if s["kind"] == "image"
        )
        base_res = client.post(
            "/api/predict",
            json={
                "model_id": entry.id,
                "source_kind": "sample",
                "source_id": sample["id"],
                "conf_floor": 0.05,
            },
        )
        assert base_res.status_code == 200
        base = base_res.json()
        assert len(base["boxes"]) == 2
        assert base["quality"] is not None
        assert "blur_score" in base["quality"]
        assert base["tile_grid"] is None

        tiled_res = client.post(
            "/api/predict",
            json={
                "model_id": entry.id,
                "source_kind": "sample",
                "source_id": sample["id"],
                "conf_floor": 0.05,
                "enhancers": {
                    "tiled": {
                        "enabled": True,
                        "tile_size": 180,
                        "overlap": 0.2,
                        "full_image": True,
                        "drop_cut_boxes": True,
                        "merge": "wbf",
                    }
                },
                "pre": {
                    "roi": [10, 10, 300, 220],
                    "quality_gate": {"enabled": True, "min_blur": 5.0},
                },
                "post": {
                    "zone": {
                        "polygons": [[[0, 0], [150, 0], [150, 200], [0, 200]]],
                        "mode": "center",
                    },
                    "size": {"min_area": 100.0},
                },
            },
        )
        assert tiled_res.status_code == 200
        tiled_data = tiled_res.json()
        assert isinstance(tiled_data["tile_grid"], list)
        assert len(tiled_data["tile_grid"]) > 1
        assert len(tiled_data["boxes"]) == 1  # only left box falls inside zone polygon
        assert tiled_data["disagreement"] is not None

        tta_res = client.post(
            "/api/predict",
            json={
                "model_id": entry.id,
                "source_kind": "sample",
                "source_id": sample["id"],
                "enhancers": {"tta": {"enabled": True, "flips": ["h"], "scales": [1.0]}},
            },
        )
        assert tta_res.status_code == 200
        assert tta_res.json()["disagreement"] is not None

        # Base Pipeline must remain completely unmutated.
        assert len(pipe.pre_hooks.hooks) == 0
        assert len(pipe.post_filters) == 0
        assert pipe.quality_gate is None


def test_export_annotations_all_formats(studio):
    server, _ = studio
    with _client(server.url) as client:
        sample = next(
            s for s in client.get("/api/samples").json()["samples"] if s["kind"] == "image"
        )
        common = {
            "source_kind": "sample",
            "source_id": sample["id"],
            "boxes": [[10, 20, 110, 120]],
            "scores": [0.88],
            "class_ids": [2],
            "class_names": ["dog"],
        }
        yolo = client.post("/api/export-annotations", json={**common, "format": "yolo"})
        assert yolo.status_code == 200
        assert yolo.text.strip().startswith("2 ")

        coco = client.post("/api/export-annotations", json={**common, "format": "coco"})
        assert coco.status_code == 200
        coco_doc = coco.json()
        assert len(coco_doc["annotations"]) == 1
        assert coco_doc["categories"] == [{"id": 2, "name": "dog"}]

        csv_r = client.post("/api/export-annotations", json={**common, "format": "csv"})
        assert csv_r.status_code == 200
        assert "dog" in csv_r.text

        json_r = client.post("/api/export-annotations", json={**common, "format": "json"})
        assert json_r.status_code == 200
        assert json_r.json()["class_names"] == ["dog"]

        png_r = client.post("/api/export-annotations", json={**common, "format": "annotated_png"})
        assert png_r.status_code == 200
        assert png_r.headers["content-type"] == "image/png"
        assert png_r.content.startswith(b"\x89PNG")


def test_diff_endpoint(studio):
    server, _ = studio
    base_pipe = _make_fake_pipeline(
        boxes=[[20, 20, 100, 100], [180, 40, 240, 120]],
        scores=[0.9, 0.7],
        class_ids=[0, 1],
    )
    cand_pipe = _make_fake_pipeline(
        boxes=[[22, 22, 102, 102], [200, 140, 260, 200]],
        scores=[0.8, 0.65],
        class_ids=[0, 2],
    )
    m1 = server.state.register_model(base_pipe, target="baseline")
    m2 = server.state.register_model(cand_pipe, target="candidate")

    with _client(server.url) as client:
        sample = next(
            s for s in client.get("/api/samples").json()["samples"] if s["kind"] == "image"
        )
        r = client.post(
            "/api/diff",
            json={
                "source_kind": "sample",
                "source_id": sample["id"],
                "baseline": {"model_id": m1.id, "conf": 0.25, "iou": 0.45, "enhancers": {}},
                "candidate": {"model_id": m2.id, "conf": 0.25, "iou": 0.45, "enhancers": {}},
                "iou_match": 0.5,
            },
        )
        assert r.status_code == 200
        doc = r.json()
        assert len(doc["matches"]) == 1
        assert doc["matches"][0]["same_class"] is True
        assert abs(doc["matches"][0]["score_delta"] - (-0.1)) < 1e-4
        assert doc["baseline_only"] == [1]
        assert doc["candidate_only"] == [1]
        assert doc["summary"]["total_matched"] == 1


def test_track_sse_download_cancel_and_webcam_frame(studio):
    server, _ = studio
    pipe = _make_fake_pipeline(boxes=[[30, 30, 90, 90]], scores=[0.9], class_ids=[0])
    entry = server.state.register_model(pipe, target="fake-track")

    with _client(server.url, timeout=20.0) as client:
        vid = next(
            s for s in client.get("/api/samples").json()["samples"] if s["kind"] == "video"
        )
        start = client.post(
            "/api/track/start",
            json={
                "model_id": entry.id,
                "source_kind": "sample",
                "source_id": vid["id"],
                "tracker": "bytetrack",
                "max_frames": 3,
                "save_video": True,
            },
        )
        assert start.status_code == 200
        job_id = start.json()["job_id"]

        events = []
        with client.stream("GET", f"/api/track/{job_id}/stream") as stream:
            assert stream.status_code == 200
            cur_event = None
            for line in stream.iter_lines():
                if line.startswith("event: "):
                    cur_event = line[7:].strip()
                elif line.startswith("data: ") and cur_event:
                    events.append((cur_event, json.loads(line[6:])))
                    cur_event = None

        frame_events = [d for ev, d in events if ev == "frame"]
        done_events = [d for ev, d in events if ev == "done"]
        assert len(frame_events) == 3
        assert frame_events[0]["jpeg_b64"]
        assert frame_events[0]["frame_count"] == 3
        assert frame_events[0]["fps"] > 0
        assert done_events and done_events[0]["frames"] == 3
        assert done_events[0]["has_jsonl"] is True

        jsonl = client.get(f"/api/track/{job_id}/download?format=jsonl")
        assert jsonl.status_code == 200
        assert len(jsonl.text.strip().splitlines()) == 3

        cancel = client.post(f"/api/track/{job_id}/cancel")
        assert cancel.status_code == 200
        assert cancel.json() == {"cancelled": True}

        # Webcam frame tracking maintains session ID across calls
        jpeg = _encode_jpeg(200, 160)
        f1 = client.post(
            f"/api/track/frame?model_id={entry.id}&tracker=bytetrack&session_id=cam1",
            content=jpeg,
            headers={"Content-Type": "image/jpeg"},
        )
        assert f1.status_code == 200
        d1 = f1.json()
        assert d1["session_id"] == "cam1"
        assert len(d1["track_ids"]) == 1

        f2 = client.post(
            f"/api/track/frame?model_id={entry.id}&tracker=bytetrack&session_id=cam1",
            content=jpeg,
            headers={"Content-Type": "image/jpeg"},
        )
        assert f2.status_code == 200
        assert f2.json()["track_ids"] == d1["track_ids"]


def test_uploaded_video_can_be_tracked(studio):
    server, tmp_path = studio
    pipe = _make_fake_pipeline(boxes=[[30, 30, 90, 90]], scores=[0.9], class_ids=[0])
    entry = server.state.register_model(pipe, target="fake-upload-track")

    clip = _write_test_video(tmp_path / "uploaded_clip.mp4", frames=3)

    with _client(server.url, timeout=20.0) as client:
        up = client.post(
            "/api/media/upload",
            files={"file": ("uploaded_clip.mp4", io.BytesIO(clip.read_bytes()), "video/mp4")},
        )
        assert up.status_code == 200
        media = up.json()
        assert media["kind"] == "video"
        assert media["width"] == 160 and media["height"] == 120

        start = client.post(
            "/api/track/start",
            json={
                "model_id": entry.id,
                "source_kind": "upload",
                "source_id": media["id"],
                "tracker": "bytetrack",
                "max_frames": 3,
                "save_video": False,
            },
        )
        assert start.status_code == 200
        job_id = start.json()["job_id"]

        events = []
        with client.stream("GET", f"/api/track/{job_id}/stream") as stream:
            assert stream.status_code == 200
            cur_event = None
            for line in stream.iter_lines():
                if line.startswith("event: "):
                    cur_event = line[7:].strip()
                elif line.startswith("data: ") and cur_event:
                    events.append((cur_event, json.loads(line[6:])))
                    cur_event = None

        frames = [d for ev, d in events if ev == "frame"]
        done = [d for ev, d in events if ev == "done"]
        assert len(frames) == 3
        assert frames[0]["jpeg_b64"]
        assert done and done[0]["frames"] == 3


def test_bench_and_export_model(studio):
    server, tmp_path = studio
    pipe = _make_fake_pipeline()
    entry = server.state.register_model(pipe, target="yolov7")

    with _client(server.url, timeout=15.0) as client:
        bench_r = client.post(
            "/api/bench",
            json={"model_id": entry.id, "batch_sizes": [1], "runs": 2, "warmup": 1},
        )
        assert bench_r.status_code == 200
        rep = bench_r.json()["report"]
        assert len(rep["results"]) == 1
        assert rep["runs"] == 2

        # Export validation rejects root
        bad = client.post("/api/export-model", json={"model_id": entry.id, "out_dir": "/"})
        assert bad.status_code == 400
        assert bad.json()["code"] == "BAD_REQUEST"

        out_dir = tmp_path / "exported_bundle"

        def _fake_export(det, target_dir, **kwargs):
            p = Path(target_dir)
            p.mkdir(parents=True, exist_ok=True)
            (p / "odii.json").write_text('{"schema_version": 1, "model_name": "fake"}')
            (p / "model.onnx").write_bytes(b"123456")
            return p

        with patch("odii.export", side_effect=_fake_export):
            exp_r = client.post(
                "/api/export-model",
                json={"model_id": entry.id, "out_dir": str(out_dir), "verify": True},
            )
        assert exp_r.status_code == 200
        data = exp_r.json()
        assert data["onnx_bytes"] == 6
        assert data["verified"] is True
        assert data["manifest"]["model_name"] == "fake"


def test_torch_model_calls_are_serialized(studio):
    server, _ = studio
    pipe = _make_fake_pipeline(is_torch=True, delay_s=0.05)
    entry = server.state.register_model(pipe, target="yolov7")

    with _client(server.url, timeout=15.0) as client:
        sample = next(
            s for s in client.get("/api/samples").json()["samples"] if s["kind"] == "image"
        )
        errors: list[Exception] = []

        def _call():
            try:
                r = client.post(
                    "/api/predict",
                    json={
                        "model_id": entry.id,
                        "source_kind": "sample",
                        "source_id": sample["id"],
                    },
                )
                assert r.status_code == 200
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=_call) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        assert pipe.model.max_active == 1


def test_cli_ui_parser_defaults_and_flags():
    a = cli.build_parser().parse_args(["ui"])
    assert a.cmd == "ui"
    assert a.models == []
    assert a.host == "127.0.0.1"
    assert a.port == 7860
    assert a.device == "auto"
    assert a.no_open is False
    assert a.trust is False

    b = cli.build_parser().parse_args(
        [
            "ui",
            "output/domains/dental.onnx",
            "--port",
            "9000",
            "--no-open",
            "--samples-dir",
            "my_samples",
            "--weights-dir",
            "my_weights",
            "--trust",
        ]
    )
    assert b.models == ["output/domains/dental.onnx"]
    assert b.port == 9000
    assert b.no_open is True
    assert b.samples_dir == "my_samples"
    assert b.weights_dir == "my_weights"
    assert b.trust is True

    c = cli.build_parser().parse_args(["ui", "rfdetr-s", "dfine-s"])
    assert c.models == ["rfdetr-s", "dfine-s"]


@pytest.mark.parametrize("headers", [
    {"Origin": "https://evil.example"}, {"Origin": "null"}, {"Host": "evil.example"},
    {"Host": "evil.example:7860", "Origin": "http://evil.example:7860"},
])
def test_other_websites_are_refused(studio, headers):
    server, _ = studio
    with _client(server.url) as client, patch("odii.load") as load:
        for method, path in (("GET", "/api/catalog"), ("POST", "/api/models/load"),
                             ("POST", "/api/models/upload?name=a.pt"), ("DELETE", "/api/models/x"),
                             ("OPTIONS", "/api/models/load")):
            res = client.request(method, path, headers=headers, content=b"{}" * (method == "POST"))
            assert res.status_code == 403, (method, path)
            assert res.json()["code"] == "FORBIDDEN"
            assert "access-control-allow-origin" not in res.headers
        load.assert_not_called()


def test_own_page_and_dev_server_are_allowed(studio):
    server, _ = studio
    with _client(server.url) as client:
        for origin in (server.url, "http://localhost:5173"):
            res = client.get("/api/health", headers={"Origin": origin})
            assert res.status_code == 200
            assert res.headers["access-control-allow-origin"] == origin


def test_a_server_opened_to_the_network_accepts_its_own_name(tmp_path):
    with (
        UIServer(host="0.0.0.0", port=0, root_dir=tmp_path) as server,
        _client(f"http://127.0.0.1:{server.server_address[1]}") as client,
    ):
        own = {"Host": "studio.lan:7860", "Origin": "http://studio.lan:7860"}
        assert client.get("/api/health", headers=own).status_code == 200
        other = {"Host": "studio.lan:7860", "Origin": "https://evil.example"}
        assert client.get("/api/health", headers=other).status_code == 403


def test_allowed_hosts_limit_a_server_bound_to_the_network(tmp_path):
    # as in a container: bound to 0.0.0.0, reached through a port published on this computer
    with (
        UIServer(host="0.0.0.0", port=0, root_dir=tmp_path,
                 allowed_hosts=["Studio.lan"]) as server,
        _client(f"http://127.0.0.1:{server.server_address[1]}") as client,
    ):
        for host in ("localhost:7860", "127.0.0.1:7860", "[::1]:7860", "studio.lan:7860"):
            own = {"Host": host, "Origin": f"http://{host}"}
            assert client.get("/api/health", headers=own).status_code == 200, host
        rebound = {"Host": "evil.example:7860", "Origin": "http://evil.example:7860",
                   "Sec-Fetch-Site": "same-origin"}
        assert client.get("/api/health", headers=rebound).status_code == 403
        assert client.post("/api/models/load", json={}, headers=rebound).status_code == 403


def test_allowed_hosts_also_apply_to_a_server_bound_to_this_computer(tmp_path):
    # as behind a proxy on the same computer that keeps the public name
    with (
        UIServer(host="127.0.0.1", port=0, root_dir=tmp_path,
                 allowed_hosts=["studio.lan"]) as server,
        _client(server.url) as client,
    ):
        assert client.get("/api/health", headers={"Host": "studio.lan"}).status_code == 200
        assert client.get("/api/health", headers={"Host": "evil.example"}).status_code == 403


def test_inspect_says_what_is_missing(studio):
    server, tmp_path = studio
    path = str(tmp_path / "weights" / "helmets.pt")
    names = tmp_path / "data.yaml"
    names.write_text("names: [a, b, c]")
    with _client(server.url) as client:
        def inspect(**payload):
            return client.post("/api/models/inspect", json=payload)

        info = inspect(model=f"  '{path}' ").json()["info"]  # as pasted from a file manager
        assert (info["name"], info["model"], info["title"]) == ("helmets.pt", "yolov7", "YOLOv7")
        assert info["needs"] == ["names"] and info["names_problem"] is None
        assert inspect(model=path, names="a, b").json()["info"]["names_problem"] == (
            "The model has 3 classes, but this gives 2 names.")
        assert inspect(model=path, names=str(names)).json()["info"]["given_names"] == ["a", "b", "c"]
        assert "not found" in inspect(model=path, names="no.txt").json()["info"]["names_problem"]
        assert inspect(model="rfdetr-s").json()["info"]["auto_download"] is True
        assert inspect(model="yolox-s").json()["info"]["auto_download"] is False
        assert "damaged" in inspect(
            model=str(tmp_path / "weights" / "damaged.pt")).json()["info"]["problem"]
        assert inspect(model="nope.pt").status_code == 404
        assert inspect(model=" ").status_code == 400


def test_trained_file_loads_with_its_options(studio):
    server, tmp_path = studio
    path = str(tmp_path / "weights" / "helmets.pt")
    with _client(server.url) as client:
        with patch("odii.load", return_value=_make_fake_pipeline()) as load:
            res = client.post("/api/models/load", json={
                "model": path, "names": "hat, vest, boots", "size": 512})
        assert res.status_code == 200
        load.assert_called_once_with(path, weights=None, device="auto",
                                     class_names=["hat", "vest", "boots"], size=512)
        model = res.json()["model"]
        assert (model["label"], model["target"], model["weights"]) == ("helmets.pt", "yolov7", path)
        assert model["options"] == {"names": ["hat", "vest", "boots"], "size": 512}

        with patch("odii.load", return_value=_make_fake_pipeline()) as load:
            client.post("/api/models/load", json={"model": "rfdetr-s"})
        assert load.call_args.kwargs["weights"] == "Roboflow/rf-detr-small"

        with patch("odii.load", side_effect=RuntimeError("size mismatch")):
            res = client.post("/api/models/load", json={"model": path})
        assert res.status_code == 400 and "size mismatch" in res.json()["error"]


def test_uploaded_model_file(studio):
    server, tmp_path = studio
    data = (tmp_path / "weights" / "helmets.pt").read_bytes()
    with _client(server.url) as client:
        saved = client.post("/api/models/upload", params={"name": "../my best.pt"}, content=data)
        assert saved.status_code == 200
        path = Path(saved.json()["path"])
        assert saved.json()["name"] == "my best.pt" and path.read_bytes() == data
        assert server.state.temp_path in path.parents
        assert client.post("/api/models/inspect",
                           json={"model": str(path)}).json()["info"]["model"] == "yolov7"
        with patch("odii.load", return_value=_make_fake_pipeline()):
            model = client.post("/api/models/load", json={"model": str(path)}).json()["model"]
        assert model["weights"] == model["label"] == "my best.pt"  # not the temporary path

        for name, content in (("photo.jpg", b"x"), ("a.sh", b"x"), ("", b"x"), ("a.pt", b"")):
            res = client.post("/api/models/upload", params={"name": name}, content=content)
            assert res.status_code == 400, name
    server.shutdown()
    assert not path.exists()


def test_cli_ui_starts_with_a_trained_file(monkeypatch):
    import odii.ui.server as ui

    seen = {}
    monkeypatch.setattr(ui, "serve_ui", lambda **kw: seen.update(kw))
    with patch("odii.load", return_value=_make_fake_pipeline()) as load:
        assert cli.main(["ui", "rfdetr-s"]) == 0
        assert load.call_args.kwargs["weights"] == "Roboflow/rf-detr-small"
        assert cli.main(["ui", "best.pt", "--names", "a,b", "--size", "512"]) == 0
    assert seen["initial_target"] == "best.pt"
    assert {k: v for k, v in seen["initial_options"].items() if v} == {"names": ["a", "b"], "size": 512}


def test_cli_ui_preloads_multiple_models(monkeypatch):
    import odii.ui.server as ui

    seen = {}
    monkeypatch.setattr(ui, "serve_ui", lambda **kw: seen.update(kw))
    p1, p2 = _make_fake_pipeline(), _make_fake_pipeline()
    with patch("odii.load", side_effect=[p1, p2]) as load:
        assert cli.main(["ui", "rfdetr-s", "dfine-s"]) == 0
    assert load.call_args_list[0].args == ("rfdetr-s",)
    assert load.call_args_list[1].args == ("dfine-s",)
    assert seen["initial_target"] == "rfdetr-s"
    assert seen["initial_detector"] is p1
    assert len(seen["initial_models"]) == 1
    assert seen["initial_models"][0]["target"] == "dfine-s"
    assert seen["initial_models"][0]["detector"] is p2

    seen.clear()
    p3, p4 = _make_fake_pipeline(), _make_fake_pipeline()
    with patch("odii.load", side_effect=[p3, p4]) as load:
        assert cli.main(["ui", "rfdetr-s", "yolox-s=weights/yolox_s.pth,size=512"]) == 0
    assert load.call_args_list[1].args == ("yolox-s",)
    assert load.call_args_list[1].kwargs["weights"] == "weights/yolox_s.pth"
    assert load.call_args_list[1].kwargs["size"] == 512
    assert seen["initial_target"] == "rfdetr-s"
    assert seen["initial_models"][0]["target"] == "yolox-s"
    assert seen["initial_models"][0]["weights"] == "weights/yolox_s.pth"
    assert seen["initial_models"][0]["options"] == {"size": 512}


def test_cli_ui_rejects_weights_flag_with_multiple_models(capsys):
    rc = cli.main(["ui", "rfdetr-s", "dfine-s", "--weights", "a.pth"])
    assert rc == 2
    assert "--weights" in capsys.readouterr().err


def test_serve_ui_registers_initial_models(tmp_path: Path):
    from odii.ui.server import UIServer, serve_ui

    captured = {}

    def _fake_serve_forever(self, *, open_browser: bool = False):
        captured["models"] = self.state.list_models()
        self.shutdown()

    p1 = _make_fake_pipeline()
    p2 = _make_fake_pipeline()
    with patch.object(UIServer, "serve_forever", _fake_serve_forever):
        serve_ui(
            port=0,
            open_browser=False,
            initial_detector=p1,
            initial_target="rfdetr-s",
            initial_models=[{"detector": p2, "target": "dfine-s", "device": "cpu"}],
        )
    assert [m["target"] for m in captured["models"]] == ["rfdetr-s", "dfine-s"]


def test_own_origin_vite_ports_and_sec_fetch_site(studio):
    server, _ = studio
    with _client(server.url) as client:
        for origin in (
            server.url,
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ):
            res = client.get("/api/health", headers={"Origin": origin})
            assert res.status_code == 200, origin
            assert res.headers["access-control-allow-origin"] == origin

        for bad_origin in (
            "http://127.0.0.1:9999",
            "http://localhost:3000",
            "http://evil.example:5173",
            "ftp://localhost:5173",
            "http://localhost:notaport",
        ):
            res = client.get("/api/health", headers={"Origin": bad_origin})
            assert res.status_code == 403, bad_origin
            assert res.json()["code"] == "FORBIDDEN"

        cross = client.get("/api/health", headers={"Sec-Fetch-Site": "cross-site"})
        assert cross.status_code == 403
        assert cross.json()["code"] == "FORBIDDEN"

        same = client.get("/api/health", headers={"Sec-Fetch-Site": "same-origin"})
        assert same.status_code == 200


def test_static_null_byte_and_track_job_id_guards(tmp_path: Path):
    static_dir = tmp_path / "static"
    static_dir.mkdir(parents=True)
    (static_dir / "index.html").write_text("<html><body>OK</body></html>", encoding="utf-8")

    with (
        UIServer(host="127.0.0.1", port=0, static_dir=static_dir, root_dir=tmp_path) as server,
        _client(server.url, timeout=5.0) as client,
    ):
        r = client.get("/assets/app.js%00.png")
        assert r.status_code == 400
        assert r.json()["code"] == "BAD_REQUEST"

        assert client.get("/api/track/..%2Fsecret/download").status_code == 404
        assert client.get("/api/track//download").status_code == 404
        assert client.post("/api/track/..%2Fsecret/cancel").status_code == 404
        assert client.post("/api/track//cancel").status_code == 404


def test_export_annotations_class_ids_oom_cap(studio):
    server, _ = studio
    with _client(server.url) as client:
        sample = next(
            s for s in client.get("/api/samples").json()["samples"] if s["kind"] == "image"
        )
        for bad_cids in ([100_000_000], [-1], [10_001]):
            res = client.post(
                "/api/export-annotations",
                json={
                    "source_kind": "sample",
                    "source_id": sample["id"],
                    "format": "json",
                    "boxes": [[10, 20, 30, 40]],
                    "scores": [0.9],
                    "class_ids": bad_cids,
                    "class_names": ["x"],
                },
            )
            assert res.status_code == 400, bad_cids
            assert res.json()["code"] == "BAD_REQUEST"


def test_export_model_rejects_sensitive_dirs_and_allows_temp(studio):
    server, tmp_path = studio
    entry = server.state.register_model(_make_fake_pipeline(), target="yolov7")

    with _client(server.url) as client:
        for bad_dir in (
            "/",
            "~",
            "~/.ssh",
            "~/.ssh/sub",
            "~/.gnupg/sub",
            "~/.aws/sub",
            str(tmp_path / ".git" / "hooks"),
            "/etc/odii_test",
            "/usr/odii_test",
            "/System/odii_test",
            "/bin/odii_test",
            "/sbin/odii_test",
            "/var/log/odii_test",
        ):
            r = client.post("/api/export-model", json={"model_id": entry.id, "out_dir": bad_dir})
            assert r.status_code == 400, bad_dir
            assert r.json()["code"] == "BAD_REQUEST"

        out_dir = tmp_path / "temp_ok_bundle"

        def _fake_export(det, target_dir, **kwargs):
            p = Path(target_dir)
            p.mkdir(parents=True, exist_ok=True)
            (p / "odii.json").write_text('{"schema_version": 1}')
            (p / "model.onnx").write_bytes(b"ok")
            return p

        with patch("odii.export", side_effect=_fake_export):
            ok_r = client.post(
                "/api/export-model",
                json={"model_id": entry.id, "out_dir": str(out_dir), "verify": False},
            )
        assert ok_r.status_code == 200


def test_input_validation_returns_400(studio):
    server, _ = studio
    pipe = _make_fake_pipeline()
    entry = server.state.register_model(pipe, target="fake-det")

    with _client(server.url) as client:
        sample = next(
            s for s in client.get("/api/samples").json()["samples"] if s["kind"] == "image"
        )

        # predict: non-finite / bool / out-of-range + bad pre.roi / tta.scales
        for bad_predict in (
            {"conf_floor": True},
            {"conf_floor": "nan"},
            {"conf_floor": "inf"},
            {"conf_floor": 1.5},
            {"iou": -0.1},
            {"pre": {"roi": [0, 0, "nan", 10]}},
            {"enhancers": {"tta": {"enabled": True, "scales": [float("inf") if False else "inf"]}}},
            {"enhancers": {"tta": {"enabled": True, "scales": [True]}}},
        ):
            r = client.post(
                "/api/predict",
                json={
                    "model_id": entry.id,
                    "source_kind": "sample",
                    "source_id": sample["id"],
                    **bad_predict,
                },
            )
            assert r.status_code == 400, bad_predict
            assert r.json()["code"] == "BAD_REQUEST"

        # diff: out-of-range conf / iou / iou_match + NaN
        for bad_diff in (
            {"iou_match": 1.2},
            {"iou_match": "nan"},
            {"baseline": {"model_id": entry.id, "conf": -0.5}},
            {"candidate": {"model_id": entry.id, "iou": "inf"}},
        ):
            payload = {
                "source_kind": "sample",
                "source_id": sample["id"],
                "baseline": {"model_id": entry.id},
                "candidate": {"model_id": entry.id},
                **bad_diff,
            }
            r = client.post("/api/diff", json=payload)
            assert r.status_code == 400, bad_diff
            assert r.json()["code"] == "BAD_REQUEST"

        # bench: bad batch_sizes / bool / zero / runs
        for bad_bench in (
            {"batch_sizes": ["abc"]},
            {"batch_sizes": [True]},
            {"batch_sizes": [0]},
            {"batch_sizes": [1], "runs": 0},
            {"batch_sizes": [1], "warmup": -1},
        ):
            r = client.post("/api/bench", json={"model_id": entry.id, **bad_bench})
            assert r.status_code == 400, bad_bench
            assert r.json()["code"] == "BAD_REQUEST"

        # track/frame: conf / iou out of range / nan / bool
        jpeg = _encode_jpeg(64, 64)
        for bad_q in ("conf=1.5", "conf=nan", "iou=-0.2", "lost_seconds=-1"):
            r = client.post(
                f"/api/track/frame?model_id={entry.id}&{bad_q}",
                content=jpeg,
                headers={"Content-Type": "image/jpeg"},
            )
            assert r.status_code == 400, bad_q
            assert r.json()["code"] == "BAD_REQUEST"

        # export-model: invalid opset
        r_exp = client.post(
            "/api/export-model",
            json={"model_id": entry.id, "out_dir": str(server.state.temp_path / "x"), "opset": 0},
        )
        assert r_exp.status_code == 400
        assert r_exp.json()["code"] == "BAD_REQUEST"

        # unreadable video upload rejected
        bad_vid = client.post(
            "/api/media/upload",
            files={"file": ("corrupt.mp4", io.BytesIO(b"not a real video"), "video/mp4")},
        )
        assert bad_vid.status_code == 400
        assert bad_vid.json()["code"] == "BAD_REQUEST"


def test_sse_terminates_when_done_without_sentinel(studio):
    import queue

    from odii.ui.state import TrackJob

    server, _ = studio
    job = TrackJob(
        id="done-no-sentinel",
        model_id="m1",
        source_name="clip.mp4",
        events=queue.Queue(maxsize=4),
        done=True,
    )
    server.state.register_track_job(job)

    with (
        _client(server.url, timeout=5.0) as client,
        client.stream("GET", "/api/track/done-no-sentinel/stream") as stream,
    ):
        assert stream.status_code == 200
        body = "".join(stream.iter_text())
        assert body == ""


def test_register_model_skips_double_identify_for_onnx(studio, tmp_path: Path):
    server, _ = studio
    onnx_path = tmp_path / "weights" / "dental.onnx"
    with patch("odii.ui.state.identify") as mock_identify:
        entry = server.state.register_model(_make_fake_pipeline(), target=str(onnx_path))
    mock_identify.assert_not_called()
    assert entry.label == "dental.onnx"
    assert entry.target == str(onnx_path)
    assert entry.weights is None


def test_non_loopback_serve_forever_warns_stderr(tmp_path: Path, capsys):
    server = UIServer(host="0.0.0.0", port=0, root_dir=tmp_path)
    timer = threading.Timer(0.1, server.shutdown)
    timer.start()
    try:
        server.serve_forever(open_browser=False)
    finally:
        timer.cancel()
    err = capsys.readouterr().err
    assert "WARNING" in err
    assert "non-loopback" in err


# -- model ensembles ----------------------------------------------------------

_BOX_A = [20, 30, 120, 150]
_BOX_B = [160, 40, 240, 140]
_BOX_C = [200, 160, 280, 220]


def _register_pair(server, **kwargs):
    """Two models that share one box, with class lists that only partly overlap."""
    first = _make_fake_pipeline(
        boxes=[_BOX_A, _BOX_B], scores=[0.9, 0.8], class_ids=[0, 1], names=["person", "car"],
        **kwargs,
    )
    second = _make_fake_pipeline(
        boxes=[_BOX_A, _BOX_C], scores=[0.7, 0.6], class_ids=[1, 0], names=["dog", "person"],
        **kwargs,
    )
    return (
        server.state.register_model(first, target="first"),
        server.state.register_model(second, target="second"),
    )


def _sample_id(client) -> str:
    samples = client.get("/api/samples").json()["samples"]
    return next(s for s in samples if s["kind"] == "image")["id"]


def _predict(client, model_id, ensemble_ids=None, **extra):
    payload = {
        "model_id": model_id,
        "source_kind": "sample",
        "source_id": _sample_id(client),
        "conf_floor": 0.05,
        **extra,
    }
    if ensemble_ids is not None:
        enhancers = payload.setdefault("enhancers", {})
        enhancers["ensemble"] = {"enabled": True, "model_ids": ensemble_ids, "merge": "wbf"}
    return client.post("/api/predict", json=payload)


def _by_class(data) -> dict[str, list[list[int]]]:
    out: dict[str, list[list[int]]] = {}
    for name, box in zip(data["class_names"], data["boxes"]):
        out.setdefault(name, []).append([round(v) for v in box])
    return out


def _assert_unmodified(*entries):
    for entry in entries:
        det = entry.detector
        assert len(det.pre_hooks.hooks) == 0
        assert det.post_filters == ()
        assert det.classes is None


@pytest.mark.parametrize("merge", ["wbf", "nms", "soft_nms", "diou_nms"])
def test_predict_ensemble_merges_classes_by_name(studio, merge):
    server, _ = studio
    a, b = _register_pair(server)
    with _client(server.url) as client:
        res = _predict(
            client,
            a.id,
            enhancers={"ensemble": {"enabled": True, "model_ids": [b.id], "merge": merge}},
        )
    assert res.status_code == 200
    data = res.json()
    assert data["model_id"] == a.id
    found = _by_class(data)
    # the shared box is one "person", although the models number that class differently
    shared = [_BOX_A, _BOX_A] if merge == "soft_nms" else [_BOX_A]  # soft-NMS only lowers it
    assert found == {"person": shared, "car": [_BOX_B], "dog": [_BOX_C]}
    # ids index the merged names (person, car, dog), not either model's own list
    ids = dict(zip(data["class_names"], data["class_ids"]))
    assert ids == {"person": 0, "car": 1, "dog": 2}
    if merge == "wbf":
        assert data["disagreement"] is not None


def test_predict_ensemble_ids_follow_merged_names(studio):
    server, _ = studio
    a, b = _register_pair(server)
    with _client(server.url) as client:
        data = _predict(client, b.id, [a.id]).json()  # second model is now first
    merged = ["dog", "person", "car"]
    assert data["boxes"]
    assert [merged[i] for i in data["class_ids"]] == data["class_names"]


def test_predict_ensemble_ignores_repeats_and_active_model(studio):
    server, _ = studio
    a, b = _register_pair(server)
    with _client(server.url) as client:
        once = _predict(client, a.id, [b.id]).json()
        repeated = _predict(client, a.id, [a.id, b.id, b.id]).json()
        disabled = _predict(
            client,
            a.id,
            enhancers={"ensemble": {"enabled": False, "model_ids": ["nope"], "merge": "bad"}},
        ).json()
        alone = _predict(client, a.id).json()
    for key in ("boxes", "scores", "class_ids", "class_names"):
        assert repeated[key] == once[key]
        assert disabled[key] == alone[key]


@pytest.mark.parametrize(
    ("block", "message"),
    [
        ({"model_ids": "abc"}, "must be a list"),
        ({}, "must be a list"),
        ({"model_ids": [3]}, "must be a list"),
        ({"model_ids": ["not-loaded"]}, "not loaded"),
        ({"model_ids": []}, "at least one other"),
        ({"model_ids": ["SELF"]}, "at least one other"),
        ({"model_ids": ["OTHER"], "merge": "average"}, "Invalid merge method"),
    ],
)
def test_predict_ensemble_validation(studio, block, message):
    server, _ = studio
    a, b = _register_pair(server)
    ids = block.get("model_ids")
    if isinstance(ids, list):
        block = {**block, "model_ids": [{"SELF": a.id, "OTHER": b.id}.get(i, i) for i in ids]}
    with _client(server.url) as client:
        res = _predict(client, a.id, enhancers={"ensemble": {"enabled": True, **block}})
    assert res.status_code == 400
    assert res.json()["code"] == "BAD_REQUEST"
    assert message in res.json()["error"]


@pytest.mark.parametrize("wrapper", [None, "tiled", "tta", "both"])
def test_predict_ensemble_filters_every_member(studio, wrapper):
    server, _ = studio
    a, b = _register_pair(server)
    enhancers = {}
    if wrapper in ("tiled", "both"):
        # one tile covers the whole image, so the fake boxes stay where they are
        enhancers["tiled"] = {"enabled": True, "tile_size": 640}
    if wrapper in ("tta", "both"):
        enhancers["tta"] = {"enabled": True, "flips": [], "scales": [1.0]}
    zone = {"polygons": [[[0, 0], [150, 0], [150, 240], [0, 240]]]}
    with _client(server.url) as client:
        # only the shared box is inside the zone
        zoned = _predict(
            client, a.id, [b.id], enhancers=dict(enhancers), post={"zone": zone}
        ).json()
        # drops the two smallest boxes, one from each model
        sized = _predict(
            client, a.id, [b.id], enhancers=dict(enhancers), post={"size": {"min_area": 9000}}
        ).json()
        # the fakes ignore the pixels, so every member's boxes shift by the ROI offset,
        # once, however many wrappers there are
        cropped = _predict(
            client, a.id, [b.id], enhancers=dict(enhancers), pre={"roi": [10, 5, 320, 240]}
        ).json()
    assert [[round(v) for v in box] for box in zoned["boxes"]] == [_BOX_A]
    assert _by_class(sized) == {"person": [_BOX_A]}
    shifted = sorted([x1 + 10, y1 + 5, x2 + 10, y2 + 5] for x1, y1, x2, y2 in
                     (_BOX_A, _BOX_B, _BOX_C))
    assert sorted([round(v) for v in box] for box in cropped["boxes"]) == shifted
    _assert_unmodified(a, b)


def test_predict_ensemble_with_tiling(studio):
    server, _ = studio
    a, b = _register_pair(server)
    tiled = {"tiled": {"enabled": True, "tile_size": 180, "full_image": True}}
    with _client(server.url, timeout=15.0) as client:
        res = _predict(client, a.id, [b.id], enhancers=tiled)
    assert res.status_code == 200
    data = res.json()
    assert len(data["tile_grid"]) > 1
    assert set(data["class_names"]) == {"person", "car", "dog"}
    assert len(data["boxes"]) > 3
    _assert_unmodified(a, b)


def test_ensemble_class_filter_across_class_lists(studio):
    from odii.ui.api import _build_wrapped_detector
    from odii.ui.state import APIError

    server, _ = studio
    a, b = _register_pair(server)
    img = np.zeros((240, 320, 3), dtype=np.uint8)

    def run(classes):
        det, _, _ = _build_wrapped_detector(
            a.detector, members=(b.detector,), classes=classes
        )
        return det(img, conf=0.05)

    # "car" is unknown to the second model, "dog" to the first
    cars = run(["car"])
    assert cars.labels() == ["car"]
    assert cars.scores.tolist() == pytest.approx([0.8])  # not halved by the model without it
    assert run(["dog"]).labels() == ["dog"]
    assert sorted(run(["person", "car"]).labels()) == ["car", "person"]
    assert run([]).labels() == []
    with pytest.raises(APIError, match="No combined model has these classes"):
        run(["car", "zebra"])
    _assert_unmodified(a, b)


def test_ensemble_filters_need_pipelines(studio):
    from odii.ui.api import _build_wrapped_detector
    from odii.ui.state import APIError

    server, _ = studio
    a, _ = _register_pair(server)

    def opaque(image, conf=0.5, iou=0.45):
        return Detections.empty(["person"])

    with pytest.raises(APIError, match="ODII pipeline"):
        _build_wrapped_detector(
            a.detector, members=(opaque,), post={"size": {"min_area": 10}}
        )
    det, _, _ = _build_wrapped_detector(a.detector, members=(opaque,))
    assert det.detectors == [a.detector, opaque]


def test_ensemble_locks_every_member_without_deadlock(studio):
    server, _ = studio
    a, b = _register_pair(server, is_torch=True, delay_s=0.02)
    results: list[int] = []

    with _client(server.url, timeout=30.0) as client:
        sample = _sample_id(client)

        def _call(first, second):
            r = client.post(
                "/api/predict",
                json={
                    "model_id": first,
                    "source_kind": "sample",
                    "source_id": sample,
                    "enhancers": {"ensemble": {"enabled": True, "model_ids": [second]}},
                },
            )
            results.append(r.status_code)

        def _alone(model_id):
            r = client.post(
                "/api/predict",
                json={"model_id": model_id, "source_kind": "sample", "source_id": sample},
            )
            results.append(r.status_code)

        # opposite model order, plus single-model requests competing for the same locks
        pairs = [(a.id, b.id), (b.id, a.id)] * 6
        threads = [threading.Thread(target=_call, args=p, daemon=True) for p in pairs]
        threads += [threading.Thread(target=_alone, args=(i,), daemon=True) for i in (a.id, b.id)]
        for t in threads:
            t.start()
        deadline = time.monotonic() + 20.0
        for t in threads:
            t.join(max(0.0, deadline - time.monotonic()))
        assert not any(t.is_alive() for t in threads), "requests deadlocked"

    assert results == [200] * 14
    assert a.detector.model.max_active == 1
    assert b.detector.model.max_active == 1


def test_run_locked_takes_locks_in_id_order(studio):
    from odii.ui.api import _run_locked

    server, _ = studio
    entries = sorted(_register_pair(server, is_torch=True), key=lambda e: e.id)
    taken: list[str] = []

    class _Spy:
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            taken.append(self.name)

        def __exit__(self, *exc):
            taken.append(f"-{self.name}")

    for entry in entries:
        entry.lock = _Spy(entry.id)
    first, second = (e.id for e in entries)
    for order in (entries, entries[::-1]):
        taken.clear()
        _run_locked(order[0], lambda: taken.append("run"), order[1])
        assert taken == [first, second, "run", f"-{second}", f"-{first}"]


def test_compare_track_and_bench_reject_ensemble(studio):
    server, _ = studio
    a, b = _register_pair(server)
    block = {"ensemble": {"enabled": True, "model_ids": [b.id]}}
    with _client(server.url) as client:
        sample = _sample_id(client)
        source = {"source_kind": "sample", "source_id": sample}
        requests = [
            ("/api/diff", {**source, "baseline": {"model_id": a.id, "enhancers": block},
                           "candidate": {"model_id": b.id}}),
            ("/api/diff", {**source, "baseline": {"model_id": a.id},
                           "candidate": {"model_id": b.id, "enhancers": block}}),
            ("/api/track/start", {**source, "model_id": a.id, "enhancers": block}),
            ("/api/bench", {"model_id": a.id, "enhancers": block}),
        ]
        for path, payload in requests:
            res = client.post(path, json=payload)
            assert res.status_code == 400, path
            assert res.json() == {
                "error": "Combining models is only supported in Inspect",
                "code": "BAD_REQUEST",
            }


def _scores(data) -> dict[str, float]:
    return {n: round(s, 3) for n, s in zip(data["class_names"], data["scores"])}


def test_predict_ensemble_weights_follow_their_models(studio):
    server, _ = studio
    a, b = _register_pair(server)

    def run(client, ids, weights):
        block = {"enabled": True, "model_ids": ids, "weights": weights}
        res = _predict(client, a.id, enhancers={"ensemble": block})
        assert res.status_code == 200, res.text
        return _scores(res.json())

    with _client(server.url) as client:
        plain = run(client, [b.id], None)
        assert run(client, [b.id], {}) == plain
        assert run(client, [b.id], {a.id: 1, b.id: 1}) == plain
        # "car" is only the first model's and "dog" only the second's
        first = run(client, [b.id], {a.id: 3})
        second = run(client, [b.id], {b.id: 3})
        # the active model and repeats in model_ids don't move the weights along
        assert run(client, [a.id, b.id, b.id], {b.id: 3}) == second
        assert run(client, [b.id, a.id], {a.id: 3}) == first
    # the shared box is (0.9 * w1 + 0.7 * w2) / (w1 + w2)
    assert first["person"] == pytest.approx(0.85)
    assert second["person"] == pytest.approx(0.75)


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        ([1, 2], "must map model ids"),
        ({"nope": 1}, "aren't being combined"),
        ({"A": -1}, "finite and >= 0"),
        ({"A": "nan"}, "finite"),
        ({"A": float("inf")}, "finite"),
        ({"A": True}, "Invalid ensemble.weights"),
        ({"A": None}, "must be numbers"),
        ({"A": 0, "B": 0}, "sum must be > 0"),
    ],
)
def test_predict_ensemble_weights_validation(studio, weights, message):
    server, _ = studio
    a, b = _register_pair(server)
    if isinstance(weights, dict):
        weights = {{"A": a.id, "B": b.id}.get(k, k): v for k, v in weights.items()}
    block = {"enabled": True, "model_ids": [b.id], "weights": weights}
    with _client(server.url) as client:
        # written by hand, because httpx won't send Infinity
        body = json.dumps({
            "model_id": a.id, "source_kind": "sample", "source_id": _sample_id(client),
            "enhancers": {"ensemble": block},
        })
        res = client.post(
            "/api/predict", content=body, headers={"Content-Type": "application/json"}
        )
    assert res.status_code == 400, res.text
    assert res.json()["code"] == "BAD_REQUEST"
    assert message in res.json()["error"]


@pytest.mark.parametrize("block", ["ensemble", "tiled", "tta"])
def test_predict_merge_iou(studio, block):
    server, _ = studio
    a, b = _register_pair(server)

    def request(client, value):
        enhancers = {block: {"enabled": True, "tile_size": 640, "model_ids": [b.id]}}
        if value != "missing":
            enhancers[block]["merge_iou"] = value
        if block != "ensemble":
            # both models' "person" boxes overlap fully, so merge boxes that don't
            enhancers["ensemble"] = {"enabled": True, "model_ids": [b.id]}
        return _predict(client, a.id, enhancers=enhancers)

    from odii.ui import api as ui_api

    built = []
    original = ui_api._build_wrapped_detector

    def spy(*args, **kwargs):
        out = original(*args, **kwargs)
        built.append(out[0])
        return out

    with patch.object(ui_api, "_build_wrapped_detector", spy), _client(server.url) as client:
        old = request(client, "missing").json()
        explicit_null = request(client, None).json()
        assert request(client, 0.8).status_code == 200
        for bad in (1.5, -0.1, "x", True):
            res = request(client, bad)
            assert res.status_code == 400, bad
            assert f"{block}.merge_iou" in res.json()["error"]
    assert explicit_null["boxes"] == old["boxes"]
    assert [d.merge_iou for d in built[:3]] == [None, None, 0.8]


def test_diff_accepts_merge_iou(studio):
    server, _ = studio
    a, _ = _register_pair(server)
    with _client(server.url) as client:
        source = {"source_kind": "sample", "source_id": _sample_id(client)}

        def diff(value):
            side = {"model_id": a.id, "enhancers": {"tta": {"enabled": True, "merge_iou": value}}}
            return client.post(
                "/api/diff", json={**source, "baseline": side, "candidate": {"model_id": a.id}}
            )

        assert diff(0.6).status_code == 200
        assert diff(2).status_code == 400


def test_safe_header_filename():
    assert _safe_header_filename("../dir/a.jpg") == "a.jpg"
    assert _safe_header_filename("C:\\tmp\\b.jpg") == "b.jpg"

    cleaned = _safe_header_filename('../a\r\nX-Test: "1"\x00\x1f\x7f.jpg')
    assert "\r" not in cleaned
    assert "\n" not in cleaned
    assert '"' not in cleaned
    assert "\\" not in cleaned
    assert "/" not in cleaned
    assert all(32 <= ord(c) != 127 for c in cleaned)
    assert cleaned == "aX-Test: 1.jpg"
    assert _safe_header_filename('../dir\\a\r\nX-Test: "1".jpg') == "aX-Test: 1.jpg"

    assert _safe_header_filename("") == "download"
    assert _safe_header_filename("\r\n\x00\x1f\x7f") == "download"
    assert _safe_header_filename('""') == "download"


def test_sanitize_origin():
    assert _sanitize_origin("http://127.0.0.1:8000", "127.0.0.1:8000") == "http://127.0.0.1:8000"
    assert _sanitize_origin("https://studio.example", "studio.example") == "https://studio.example"
    assert _sanitize_origin("http://localhost:5173", "127.0.0.1:8000") == "http://localhost:5173"
    assert _sanitize_origin("http://127.0.0.1:4173", "localhost:8000") == "http://127.0.0.1:4173"

    # CR/LF in origin or host
    assert _sanitize_origin("http://127.0.0.1:8000\r\nX-Bad: 1", "127.0.0.1:8000") is None
    assert _sanitize_origin("http://127.0.0.1:8000", "127.0.0.1:8000\r\nX-Bad: 1") is None
    assert _sanitize_origin("http://127.0.0.1:8000\n", "127.0.0.1:8000") is None
    assert _sanitize_origin("http://127.0.0.1:8000", "127.0.0.1:8000\n") is None

    # Path, query, fragment, userinfo
    assert _sanitize_origin("http://127.0.0.1:8000/path", "127.0.0.1:8000") is None
    assert _sanitize_origin("http://127.0.0.1:8000?a=1", "127.0.0.1:8000") is None
    assert _sanitize_origin("http://127.0.0.1:8000#frag", "127.0.0.1:8000") is None
    assert _sanitize_origin("http://user@127.0.0.1:8000", "127.0.0.1:8000") is None

    # Foreign origins / non-dev ports
    assert _sanitize_origin("https://evil.example", "127.0.0.1:8000") is None
    assert _sanitize_origin("http://127.0.0.1:9999", "127.0.0.1:8000") is None
    assert _sanitize_origin("ftp://127.0.0.1:8000", "127.0.0.1:8000") is None
