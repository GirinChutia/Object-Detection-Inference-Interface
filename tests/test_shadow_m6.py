from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

import odii
from odii.detections import Detections
from odii.enhancers.shadow import ShadowPipeline

IMG = np.zeros((32, 32, 3), np.uint8)


class Fake:
    def __init__(self, score=0.9, gate: threading.Event | None = None, fail=False, device=None):
        self.score, self.gate, self.fail, self.device = score, gate, fail, device
        self.class_names = ["cat"]
        self.seen: list[np.ndarray] = []
        self.started = threading.Event()

    def __call__(self, image, conf=None, iou=None, batch_size=8):
        if isinstance(image, list):
            return [self(im) for im in image]
        self.started.set()
        if self.gate is not None:
            assert self.gate.wait(5)
        if self.fail:
            raise RuntimeError("boom")
        self.seen.append(image)
        return Detections([[1, 1, 10, 10]], [self.score], [0], self.class_names)


def _records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_returns_primary_and_logs_drift(tmp_path):
    with odii.shadow(Fake(0.9), Fake(0.7), tmp_path) as s:
        out = s(IMG)
    assert out.scores[0] == pytest.approx(0.9)
    (rec,) = _records(tmp_path / "drift.jsonl")
    assert rec["matched"] == 1 and rec["mean_score_delta"] == pytest.approx(-0.2, abs=1e-6)
    assert s.stats == {"frames": 1, "sampled_out": 0, "dropped": 0, "processed": 1, "errors": 0}


def test_slow_candidate_drops_and_counts_without_blocking(tmp_path):
    gate = threading.Event()
    candidate = Fake(gate=gate)
    s = ShadowPipeline(Fake(), candidate, tmp_path, max_queue=2)
    s(IMG)
    assert candidate.started.wait(5)  # one in flight, queue now empty
    for _ in range(5):
        s(IMG)
    assert s.stats["dropped"] == 3
    gate.set()
    s.close()
    assert s.stats["processed"] == 3


def test_frame_is_copied_and_caller_edits_do_not_skew(tmp_path):
    gate = threading.Event()
    candidate = Fake(gate=gate)
    s = ShadowPipeline(Fake(), candidate, tmp_path)
    frame = IMG.copy()
    out = s(frame)
    frame[:] = 255
    out.xyxy += 100
    gate.set()
    s.close()
    assert candidate.seen[0].max() == 0
    assert _records(tmp_path / "drift.jsonl")[0]["matched"] == 1


def test_candidate_errors_are_logged_not_raised(tmp_path):
    with odii.shadow(Fake(), Fake(fail=True), tmp_path) as s:
        s([IMG, IMG])
    assert s.stats["errors"] == 2
    assert "boom" in _records(tmp_path / "drift.jsonl")[0]["error"]


def test_sample_rate_zero_and_calls_after_close(tmp_path):
    s = odii.shadow(Fake(), Fake(), tmp_path, sample_rate=0.0)
    s(IMG)
    assert s.stats["sampled_out"] == 1
    s.close()
    s.close()
    s2 = odii.shadow(Fake(), Fake(), tmp_path)
    s2.close()
    assert len(s2(IMG)) == 1 and s2.stats["dropped"] == 1


def test_stream_runs_through_shadow(tmp_path):
    with odii.shadow(Fake(), Fake(), tmp_path, max_queue=16) as s:
        assert len(list(s.stream([IMG, IMG, IMG]))) == 3
    assert s.stats["processed"] == 3


def test_shared_accelerator_warns_cpu_does_not(tmp_path, recwarn):
    mps, cpu = SimpleNamespace(type="mps"), SimpleNamespace(type="cpu")
    odii.shadow(Fake(device=cpu), Fake(device=cpu), tmp_path).close()
    assert not recwarn
    with pytest.warns(RuntimeWarning, match="mps"):
        odii.shadow(Fake(device=mps), Fake(device=mps), tmp_path).close()


@pytest.mark.parametrize("kw", [{"sample_rate": 1.5}, {"max_queue": 0}])
def test_bad_params(tmp_path, kw):
    with pytest.raises(ValueError):
        odii.shadow(Fake(), Fake(), tmp_path, **kw)
