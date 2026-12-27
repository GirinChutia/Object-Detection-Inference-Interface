import json
import subprocess
import sys

import numpy as np
import pytest

from odii.detections import Detections
from odii.post import QualityGate, TriageResult


class _MockDetector:
    def __init__(self, dets):
        self._dets = dets
        self.class_names = dets.class_names
        self.calls = 0
        self.last_kwargs = None

    def __call__(self, image, conf=None, iou=None, batch_size=8):
        self.calls += 1
        self.last_kwargs = {"conf": conf, "iou": iou}
        if conf is None:
            return self._dets
        return self._dets[self._dets.scores >= conf]


class _NoIouNoneDetector:
    """Detector that rejects iou=None to verify QualityGate omits iou when None."""

    def __init__(self, dets):
        self._dets = dets
        self.seen_ious = []

    def __call__(self, image, conf=0.25, iou=0.45):
        if iou is None:
            raise TypeError("iou must be a float, not None")
        self.seen_ious.append(iou)
        return self._dets[self._dets.scores >= conf]


def test_detections_uncertain_and_quality_gate_near_miss_and_escalation(tmp_path):
    d = Detections(
        [[0, 0, 20, 20], [30, 30, 50, 50]],
        [0.45, 0.85],
        [0, 0],
        ["defect"],
        disagreement=np.array([0.1, 0.4], np.float32),
    )
    unc = d.uncertain(low=0.3, high=0.7, max_disagreement=0.25)
    assert len(unc) == 2  # box 0 by score range, box 1 by disagreement > 0.25

    img = np.zeros((100, 100, 3), np.uint8)
    # Near-miss only (score 0.45 in [0.3, 0.7)): MUST NOT auto-ACCEPT!
    near_miss_det = _MockDetector(Detections([[0, 0, 20, 20]], [0.45], [0], ["defect"]))
    gate_no_esc = QualityGate(accept_conf=0.7, review_conf=0.3, review_dir=tmp_path)
    res = gate_no_esc(near_miss_det, img, frame_id="f001")
    assert isinstance(res, TriageResult) and res.state == "REVIEW" and not res.escalated
    assert len(res.detections) == 0 and len(res.detections.near_misses) == 1
    assert (tmp_path / "f001.jpg").is_file() and (tmp_path / "f001.json").is_file()
    saved = json.loads((tmp_path / "f001.json").read_text())
    assert saved["state"] == "REVIEW"
    assert len(saved["near_misses"]["boxes"]) == 1

    # Escalation resolves near-miss into confident detection -> ACCEPT (escalated=True)
    heavy_det = _MockDetector(Detections([[0, 0, 20, 20]], [0.92], [0], ["defect"]))
    gate_esc = QualityGate(accept_conf=0.7, review_conf=0.3, escalate_to=heavy_det)
    res_esc = gate_esc(near_miss_det, img)
    assert res_esc.state == "ACCEPT" and res_esc.escalated and heavy_det.calls == 1
    assert len(res_esc.detections) == 1

    # Failed input quality gate -> REJECT (never calls escalate_to)
    bad_det = _MockDetector(Detections.empty(["defect"]))
    bad_det._dets.meta["quality"] = {"passed": False, "reasons": ["blur"]}
    heavy_det2 = _MockDetector(Detections.empty(["defect"]))
    res_rej = QualityGate(accept_conf=0.7, review_conf=0.3, escalate_to=heavy_det2)(bad_det, img)
    assert res_rej.state == "REJECT" and heavy_det2.calls == 0
    assert res_rej.reasons == ["blur"]

    with pytest.raises(ValueError):
        QualityGate(accept_conf=0.3, review_conf=0.7)


def test_detections_uncertain_edge_cases():
    empty = Detections.empty(["a"])
    assert len(empty.uncertain()) == 0

    d = Detections(
        [[0, 0, 10, 10], [10, 10, 20, 20], [20, 20, 30, 30]],
        [0.24, 0.25, 0.60],
        [0, 0, 0],
        ["a"],
    )
    unc = d.uncertain(low=0.25, high=0.60, max_disagreement=0.1)
    assert len(unc) == 1  # half-open [low, high) and disagreement is None
    assert np.isclose(unc.scores[0], 0.25)

    for kwargs in (
        {"low": 0.7, "high": 0.3},
        {"low": -0.1, "high": 0.5},
        {"low": 0.2, "high": 1.1},
        {"low": 0.2, "high": 0.5, "max_disagreement": -0.01},
        {"low": 0.2, "high": 0.5, "max_disagreement": 1.01},
    ):
        with pytest.raises(ValueError):
            d.uncertain(**kwargs)


def test_quality_gate_clean_accept_disagreement_and_persistence(tmp_path):
    img = np.zeros((32, 32, 3), np.uint8)

    # Clean ACCEPT does not escalate and does not write to review_dir
    clean_det = _MockDetector(Detections([[0, 0, 10, 10]], [0.95], [0], ["defect"]))
    esc_det = _MockDetector(Detections.empty(["defect"]))
    gate = QualityGate(
        accept_conf=0.7,
        review_conf=0.3,
        max_disagreement=0.2,
        escalate_to=esc_det,
        review_dir=tmp_path / "reviews",
    )
    res_ok = gate.evaluate(clean_det, img)
    assert res_ok.state == "ACCEPT" and not res_ok.escalated and res_ok.reasons == []
    assert esc_det.calls == 0
    assert not (tmp_path / "reviews").exists()

    # High disagreement triggers escalation; if still unresolved -> REVIEW (escalated=True)
    dis_det = _MockDetector(
        Detections(
            [[0, 0, 10, 10]],
            [0.9],
            [0],
            ["defect"],
            disagreement=np.array([0.5], np.float32),
        )
    )
    esc_still_bad = _MockDetector(
        Detections(
            [[0, 0, 10, 10]],
            [0.88],
            [0],
            ["defect"],
            disagreement=np.array([0.45], np.float32),
        )
    )
    gate_dis = QualityGate(
        accept_conf=0.7,
        review_conf=0.3,
        max_disagreement=0.2,
        escalate_to=esc_still_bad,
        review_dir=tmp_path / "reviews",
    )
    res_dis = gate_dis(dis_det, img)
    assert res_dis.state == "REVIEW" and res_dis.escalated
    assert esc_still_bad.calls == 1
    assert any("disagreement" in r for r in res_dis.reasons)

    # Auto-generated frame_id is unique across calls
    res_dis2 = gate_dis(dis_det, img)
    assert res_dis2.state == "REVIEW"
    jpgs = sorted((tmp_path / "reviews").glob("*.jpg"))
    jsons = sorted((tmp_path / "reviews").glob("*.json"))
    assert len(jpgs) == 2 and len(jsons) == 2

    # REJECT saves artifacts and does not call escalate_to
    bad_det = _MockDetector(Detections.empty(["defect"]))
    bad_det._dets.meta["quality"] = {"passed": False, "reasons": ["dark"]}
    res_rej = gate_dis(bad_det, img, frame_id="rej1")
    assert res_rej.state == "REJECT" and not res_rej.escalated
    assert esc_still_bad.calls == 2  # unchanged
    assert (tmp_path / "reviews" / "rej1.jpg").is_file()
    rej_data = json.loads((tmp_path / "reviews" / "rej1.json").read_text(encoding="utf-8"))
    assert rej_data["state"] == "REJECT" and rej_data["reasons"] == ["dark"]


def test_quality_gate_iou_forwarding_and_validation():
    img = np.zeros((16, 16, 3), np.uint8)
    det = _NoIouNoneDetector(Detections([[0, 0, 8, 8]], [0.9], [0], ["defect"]))
    gate = QualityGate(accept_conf=0.7, review_conf=0.3)

    res = gate.evaluate(det, img)
    assert res.state == "ACCEPT" and det.seen_ious == [0.45]

    res2 = gate.evaluate(det, img, iou=0.6)
    assert res2.state == "ACCEPT" and det.seen_ious == [0.45, 0.6]

    with pytest.raises(TypeError):
        QualityGate()  # explicit thresholds required

    for args in ((-0.1, 0.3), (0.3, -0.1), (1.1, 0.3), (0.5, 0.6)):
        with pytest.raises(ValueError):
            QualityGate(*args)

    with pytest.raises(ValueError):
        QualityGate(0.7, 0.3, max_disagreement=1.5)

    with pytest.raises(ValueError):
        TriageResult(state="UNKNOWN", detections=Detections.empty(), reasons=[])


def test_triage_import_is_torch_free():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import odii.detections, odii.post, odii.post.triage; "
                "assert 'torch' not in sys.modules, 'torch was imported'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
