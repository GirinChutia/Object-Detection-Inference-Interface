"""Tests for M4 Task 2: prefetched stream() engine and Detector.stream() wiring."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from odii.detections import Detections
from odii.enhancers.ensemble import EnsemblePipeline
from odii.enhancers.tiled import TiledPipeline
from odii.enhancers.tta import TTAPipeline
from odii.io import FrameResult, stream
from odii.pipeline import Pipeline
from odii.post.triage import QualityGate
from odii.stages import ModelStage, Postprocessor, PreprocessMeta, Preprocessor


class _StubStreamDet:
    def __init__(self, delay_s=0.0):
        self.class_names = ["obj"]
        self.delay_s = delay_s
        self.calls = 0
        self.last_kwargs: dict = {}

    def __call__(self, image, conf=None, iou=None, batch_size=8):
        if self.delay_s:
            time.sleep(self.delay_s)
        self.calls += 1
        self.last_kwargs = {"conf": conf, "iou": iou, "batch_size": batch_size}
        if isinstance(image, (list, tuple)):
            return [Detections([[1, 2, 10, 12]], [0.9], [0], self.class_names) for _ in image]
        return Detections([[1, 2, 10, 12]], [0.9], [0], self.class_names)


class _StrictKwargDet:
    """Tracks exact kwargs received so we verify None conf/iou are omitted."""

    def __init__(self):
        self.class_names = ["obj"]
        self.seen_kwargs: list[dict] = []

    def __call__(self, image, **kwargs):
        self.seen_kwargs.append(dict(kwargs))
        if isinstance(image, (list, tuple)):
            return [Detections([[1, 2, 10, 12]], [0.9], [0], self.class_names) for _ in image]
        return Detections([[1, 2, 10, 12]], [0.9], [0], self.class_names)


class _StubPre(Preprocessor):
    output_format = "stub_in"

    def __call__(self, image, device):
        h, w = image.shape[:2]
        return np.zeros((1, 3, h, w), dtype=np.float32), PreprocessMeta((h, w), (h, w))


class _StubModel(ModelStage):
    input_format = "stub_in"
    output_format = "stub_out"
    is_torch = False

    def __init__(self):
        super().__init__(module=None)

    def __call__(self, x):
        b = x.shape[0]
        return np.zeros((b, 1, 6), dtype=np.float32)


class _StubPost(Postprocessor):
    input_format = "stub_out"

    def __call__(self, raw, meta, conf, iou):
        return Detections([[0, 0, 10, 10]], [0.85], [0], ["obj"])


def test_stream_directory_batched_and_early_break_cleans_up(tmp_path):
    for i in range(6):
        cv2.imwrite(str(tmp_path / f"f_{i:02d}.jpg"), np.full((64, 64, 3), i * 20, np.uint8))

    det = _StubStreamDet()
    results = list(stream(det, tmp_path, batch_size=2, prefetch=2))
    assert len(results) == 6
    assert all(isinstance(r, FrameResult) and len(r.detections) == 1 and r.latency_ms >= 0 for r in results)
    assert [r.index for r in results] == list(range(6))

    # Early break must stop background thread cleanly
    before = threading.active_count()
    gen = stream(det, tmp_path, prefetch=2)
    first = next(gen)
    assert first.index == 0
    gen.close()
    time.sleep(0.05)
    assert threading.active_count() <= before


def test_stream_drop_frames_latest_slot_and_video_file(tmp_path):
    # Video file test
    vid = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 64))
    for i in range(8):
        writer.write(np.full((64, 64, 3), i * 25, np.uint8))
    writer.release()

    det = _StubStreamDet()
    frames = list(stream(det, vid, max_frames=5))
    assert len(frames) == 5 and [f.index for f in frames] == [0, 1, 2, 3, 4]

    # drop_frames=True with slow consumer skips intermediate frames cleanly
    slow_det = _StubStreamDet(delay_s=0.03)
    imgs = [np.full((32, 32, 3), i, np.uint8) for i in range(15)]
    dropped_res = list(stream(slow_det, imgs, drop_frames=True))
    assert 1 <= len(dropped_res) <= len(imgs)
    assert dropped_res[-1].index == 14  # received the latest frame


def test_stream_glob_single_file_and_path_sequence(tmp_path):
    paths = []
    for i in range(4):
        p = tmp_path / f"img_{i:02d}.png"
        cv2.imwrite(str(p), np.full((32, 32, 3), i * 30, np.uint8))
        paths.append(p)
    # Non-image file in directory must be ignored
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")

    det = _StubStreamDet()
    glob_res = list(stream(det, str(tmp_path / "img_*.png")))
    assert [r.index for r in glob_res] == [0, 1, 2, 3]
    assert [r.source for r in glob_res] == [str(p) for p in paths]

    single_res = list(stream(det, paths[0]))
    assert len(single_res) == 1
    assert single_res[0].index == 0
    assert single_res[0].source == str(paths[0])

    seq_res = list(stream(det, [paths[2], paths[0]]))
    assert [r.source for r in seq_res] == [str(paths[2]), str(paths[0])]

    assert list(stream(det, str(tmp_path / "*.bmp"))) == []
    assert list(stream(det, paths, max_frames=0)) == []


def test_stream_validation_errors(tmp_path):
    det = _StubStreamDet()
    imgs = [np.zeros((16, 16, 3), np.uint8)]

    with pytest.raises(ValueError, match="batch_size"):
        next(stream(det, imgs, batch_size=0))
    with pytest.raises(ValueError, match="prefetch"):
        next(stream(det, imgs, prefetch=0))
    with pytest.raises(ValueError, match="max_reconnects"):
        next(stream(det, imgs, max_reconnects=-1))
    with pytest.raises(ValueError, match="reconnect_delay"):
        next(stream(det, imgs, reconnect_delay=-0.1))
    with pytest.raises(ValueError, match="max_frames"):
        next(stream(det, imgs, max_frames=-1))
    with pytest.raises(TypeError, match="source"):
        next(stream(det, object()))  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        list(stream(det, tmp_path / "does_not_exist.jpg"))
    with pytest.raises(ValueError, match="batch_size"):
        next(stream(det, imgs, batch_size=True))  # type: ignore[arg-type]


def test_stream_batched_remainder_and_kwarg_forwarding(tmp_path):
    for i in range(5):
        cv2.imwrite(str(tmp_path / f"b_{i}.jpg"), np.zeros((32, 32, 3), np.uint8))

    det = _StrictKwargDet()
    res = list(stream(det, tmp_path, batch_size=2, prefetch=2))
    assert len(res) == 5
    # 5 items with batch_size=2 -> 3 batched calls (2, 2, 1)
    assert len(det.seen_kwargs) == 3
    for kw in det.seen_kwargs:
        assert "conf" not in kw
        assert "iou" not in kw
        assert kw["batch_size"] == 2

    det2 = _StrictKwargDet()
    res2 = list(stream(det2, tmp_path, conf=0.35, iou=0.5, batch_size=2))
    assert len(res2) == 5
    for kw in det2.seen_kwargs:
        assert kw == {"conf": 0.35, "iou": 0.5, "batch_size": 2}


def test_stream_rtsp_reconnect_and_early_close_cancels_backoff():
    opens: list[int] = []

    class _FakeCap:
        def __init__(self, idx: int):
            self.idx = idx
            self.released = False
            self.reads = 0

        def isOpened(self):
            return True

        def read(self):
            self.reads += 1
            if self.idx == 0 and self.reads == 1:
                return True, np.full((16, 16, 3), 10, np.uint8)
            if self.idx == 0:
                return False, None  # simulate drop
            if self.idx == 1:
                return False, None  # failed reconnect attempt
            if self.idx == 2 and self.reads == 1:
                return True, np.full((16, 16, 3), 20, np.uint8)
            return False, None

        def release(self):
            self.released = True

    def _factory(_src):
        idx = len(opens)
        opens.append(idx)
        return _FakeCap(idx)

    det = _StubStreamDet()
    with patch("cv2.VideoCapture", side_effect=_factory):
        res = list(
            stream(
                det,
                "rtsp://example.invalid/live",
                reconnect=True,
                max_reconnects=2,
                reconnect_delay=0.005,
                max_frames=2,
            )
        )
    assert [r.index for r in res] == [0, 1]
    assert len(opens) == 3

    # Early close must cancel long backoff sleep immediately
    class _AlwaysDropCap:
        def isOpened(self):
            return True

        def read(self):
            if not getattr(self, "_sent", False):
                self._sent = True
                return True, np.zeros((16, 16, 3), np.uint8)
            return False, None

        def release(self):
            pass

    t0 = time.perf_counter()
    with patch("cv2.VideoCapture", return_value=_AlwaysDropCap()):
        gen = stream(
            det,
            0,
            reconnect=True,
            max_reconnects=5,
            reconnect_delay=5.0,
        )
        first = next(gen)
        assert first.index == 0
        time.sleep(0.05)  # allow producer to enter backoff wait
        gen.close()
    assert time.perf_counter() - t0 < 1.0


def test_stream_propagates_producer_exception(tmp_path):
    bad = tmp_path / "missing.jpg"
    det = _StubStreamDet()

    with pytest.raises(FileNotFoundError):
        list(stream(det, [bad], drop_frames=False))

    with pytest.raises(FileNotFoundError):
        list(stream(det, [bad], drop_frames=True))


def test_stream_triage_gate_populates_state_and_quality():
    class _TriageDet:
        class_names = ("obj",)

        def __call__(self, image, conf=None, iou=None):
            val = int(image[0, 0, 0])
            if val == 0:
                d = Detections([[0, 0, 5, 5]], [0.9], [0], ["obj"], meta={"quality": {"passed": True}})
                return d
            if val == 1:
                d = Detections([[0, 0, 5, 5]], [0.4], [0], ["obj"], meta={"quality": {"passed": True}})
                return d
            d = Detections.empty(["obj"])
            d.meta["quality"] = {"passed": False, "reasons": ["blurry"]}
            return d

    imgs = [np.full((16, 16, 3), v, np.uint8) for v in (0, 1, 2)]
    gate = QualityGate(accept_conf=0.6, review_conf=0.2)
    res = list(stream(_TriageDet(), imgs, batch_size=2, triage_gate=gate))
    assert [r.triage_state for r in res] == ["ACCEPT", "REVIEW", "REJECT"]
    assert res[0].quality == {"passed": True}
    assert res[2].quality == {"passed": False, "reasons": ["blurry"]}
    assert len(res[0].detections) == 1
    assert len(res[1].detections) == 0
    assert res[1].detections.near_misses is not None
    assert len(res[1].detections.near_misses) == 1


def test_detector_stream_wiring():
    pipe = Pipeline(_StubPre(), _StubModel(), _StubPost(), class_names=["obj"])
    imgs = [np.zeros((32, 32, 3), np.uint8) for _ in range(3)]

    p_res = list(pipe.stream(imgs, batch_size=2))
    assert len(p_res) == 3 and all(isinstance(r, FrameResult) for r in p_res)

    t_res = list(TiledPipeline(pipe, tile_size=32).stream(imgs))
    assert len(t_res) == 3 and all(isinstance(r, FrameResult) for r in t_res)

    tta_res = list(TTAPipeline(pipe).stream(imgs))
    assert len(tta_res) == 3 and all(isinstance(r, FrameResult) for r in tta_res)

    ens_res = list(EnsemblePipeline([pipe, pipe]).stream(imgs))
    assert len(ens_res) == 3 and all(isinstance(r, FrameResult) for r in ens_res)


def test_stream_module_does_not_import_torch():
    proc = subprocess.run(
        [sys.executable, "-c", "import sys; import odii.io.stream; assert 'torch' not in sys.modules"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


def test_stream_16bit_windowing_contract(tmp_path):
    from odii.pre.hooks import Windowing

    img16 = np.full((32, 32), 40000, dtype=np.uint16)
    p16 = tmp_path / "sample_16bit.png"
    assert cv2.imwrite(str(p16), img16)

    seen_dtypes: list[np.dtype] = []

    class _SpyWindowing(Windowing):
        def __call__(self, image):
            seen_dtypes.append(image.dtype)
            return super().__call__(image)

    # WITH Windowing(): succeeds and preserves uint16 into Windowing
    pipe_with = Pipeline(
        _StubPre(),
        _StubModel(),
        _StubPost(),
        class_names=["obj"],
        pre_hooks=[_SpyWindowing()],
    )
    res = list(pipe_with.stream(tmp_path))
    assert len(res) == 1
    assert res[0].image.dtype == np.uint16
    assert seen_dtypes == [np.uint16]

    # WITHOUT Windowing(): raises ValueError mentioning Windowing
    pipe_without = Pipeline(_StubPre(), _StubModel(), _StubPost(), class_names=["obj"])
    with pytest.raises(ValueError, match="Windowing"):
        list(pipe_without.stream(tmp_path))


def test_stream_literal_bracket_filename_not_glob(tmp_path):
    p = tmp_path / "clip[1].png"
    cv2.imwrite(str(p), np.full((16, 16, 3), 50, np.uint8))

    det = _StubStreamDet()
    res = list(stream(det, str(p)))
    assert len(res) == 1
    assert res[0].source == str(p)
