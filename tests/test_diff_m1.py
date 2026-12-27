import subprocess
import sys

import numpy as np
import pytest

import odii
from odii.detections import Detections


class _StubDetector:
    def __init__(self, dets):
        self._dets = dets
        self.class_names = ["a", "b"]

    def __call__(self, image, conf=None, iou=None, batch_size=8):
        return self._dets


def test_diff_import_is_torch_free():
    code = "import sys; from odii.eval.diff import diff, DiffReport; sys.exit(int('torch' in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_diff_matches_and_regression_assertion():
    img = np.zeros((100, 100, 3), np.uint8)
    base = _StubDetector(
        Detections([[10, 10, 50, 50], [60, 60, 90, 90]], [0.9, 0.8], [0, 1], ["a", "b"])
    )
    cand_ok = _StubDetector(
        Detections([[10, 10, 50, 50], [60, 60, 90, 90]], [0.89, 0.8], [0, 1], ["a", "b"])
    )
    cand_bad = _StubDetector(Detections([[10, 10, 50, 50]], [0.5], [0], ["a", "b"]))

    rep_ok = odii.diff(base, cand_ok, [img])
    assert rep_ok.total_matched == 2 and rep_ok.total_only_baseline == 0
    assert rep_ok.total_only_candidate == 0
    assert rep_ok.mean_iou == pytest.approx(1.0)
    assert rep_ok.mean_score_delta == pytest.approx(-0.005, abs=1e-5)
    assert rep_ok.summary()["total_matched"] == 2
    rep_ok.assert_no_regression()

    rep_bad = odii.diff(base, cand_bad, [img])
    assert rep_bad.total_only_baseline == 1
    assert rep_bad.mean_score_delta == pytest.approx(-0.4, abs=1e-5)
    with pytest.raises(AssertionError):
        rep_bad.assert_no_regression(max_miss_rate=0.1)


def test_diff_empty_images():
    empty = _StubDetector(Detections.empty(["a", "b"]))
    rep = odii.diff(empty, empty, [])
    assert rep.images == []
    assert rep.total_matched == 0
    assert rep.total_only_baseline == 0
    assert rep.total_only_candidate == 0
    assert rep.mean_iou == 1.0
    assert rep.mean_score_delta == 0.0
    assert rep.mean_baseline_ms == 0.0
    assert rep.mean_candidate_ms == 0.0
    rep.assert_no_regression()


def test_diff_zero_detections_both_sides():
    img = np.zeros((100, 100, 3), np.uint8)
    empty = _StubDetector(Detections.empty(["a", "b"]))
    rep = odii.diff(empty, empty, [img])
    assert len(rep.images) == 1
    assert rep.total_matched == 0
    assert rep.total_only_baseline == 0
    assert rep.total_only_candidate == 0
    assert rep.mean_iou == 1.0
    assert rep.mean_score_delta == 0.0
    assert rep.images[0].mean_iou == 1.0
    assert rep.images[0].mean_score_delta == 0.0
    rep.assert_no_regression()


def test_diff_score_drop_triggers_assertion():
    img = np.zeros((100, 100, 3), np.uint8)
    base = _StubDetector(Detections([[10, 10, 50, 50]], [0.9], [0], ["a", "b"]))
    cand_drop = _StubDetector(Detections([[10, 10, 50, 50]], [0.7], [0], ["a", "b"]))

    rep = odii.diff(base, cand_drop, [img])
    assert rep.mean_score_delta == pytest.approx(-0.2, abs=1e-5)
    with pytest.raises(AssertionError, match="score_drop"):
        rep.assert_no_regression(max_score_drop=0.05)


def test_diff_all_missed_triggers_assertion():
    img = np.zeros((100, 100, 3), np.uint8)
    base = _StubDetector(Detections([[10, 10, 50, 50]], [0.9], [0], ["a", "b"]))
    cand_empty = _StubDetector(Detections.empty(["a", "b"]))

    rep = odii.diff(base, cand_empty, [img])
    assert rep.total_matched == 0
    assert rep.total_only_baseline == 1
    assert rep.mean_iou == 0.0
    assert rep.mean_score_delta == 0.0
    with pytest.raises(AssertionError):
        rep.assert_no_regression()
