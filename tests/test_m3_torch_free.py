from __future__ import annotations

import subprocess
import sys


def test_all_m3_enhancers_and_triage_never_import_torch():
    code = """
import sys
import tempfile
from pathlib import Path

import numpy as np

import odii
from odii.detections import Detections
from odii.pipeline import Pipeline
from odii.post import QualityGate, TriageResult, YoloNMS
from odii.pre import InputQualityGate, Letterbox
from odii.stages import ModelStage


class _DummyModel(ModelStage):
    input_format = "rgb_float01_nchw"
    output_format = "yolo_xywh_obj_cls"
    is_torch = False

    def __init__(self, primary_score: float = 0.85, secondary_score: float = 0.40):
        self.primary_score = primary_score
        self.secondary_score = secondary_score

    def __call__(self, x):
        b = x.shape[0]
        raw = np.zeros((b, 2, 85), dtype=np.float32)
        for i in range(b):
            raw[i, 0, :5] = [160.0, 160.0, 60.0, 60.0, 0.9]
            raw[i, 0, 5] = self.primary_score
            raw[i, 1, :5] = [300.0, 260.0, 50.0, 50.0, 0.9]
            raw[i, 1, 7] = self.secondary_score
        return raw


def _make_pipe(primary_score=0.85, secondary_score=0.40, class_names=None, quality_gate=None):
    return Pipeline(
        pre=Letterbox(640),
        model=_DummyModel(primary_score=primary_score, secondary_score=secondary_score),
        post=YoloNMS(),
        class_names=class_names or ["person", "bicycle", "car"],
        conf=0.25,
        iou=0.45,
        quality_gate=quality_gate,
    )


img = np.random.default_rng(0).integers(20, 220, size=(720, 960, 3), dtype=np.uint8)
dark_img = np.zeros((480, 640, 3), dtype=np.uint8)

pipe_a = _make_pipe(primary_score=0.85, secondary_score=0.40, class_names=["person", "bicycle", "car"])
pipe_b = _make_pipe(primary_score=0.80, secondary_score=0.35, class_names=["car", "person", "truck"])

# 1. odii.tiled
tiled_det = odii.tiled(pipe_a, tile_size=480, overlap=0.2, full_image=True, merge="wbf", batch_size=4)
res_tiled = tiled_det(img, conf=0.25)
assert isinstance(res_tiled, Detections)
assert len(res_tiled) >= 1
assert res_tiled.disagreement is not None

# 2. odii.tta (fast tensor-flip path on plain Pipeline)
tta_det = odii.tta(pipe_a, flips=("h", "v"), scales=(1.0,), merge="wbf")
res_tta = tta_det(img, conf=0.25)
assert isinstance(res_tta, Detections)
assert len(res_tta) >= 1
assert res_tta.disagreement is not None

# 3. odii.ensemble (class alignment + WBF)
ens_det = odii.ensemble([pipe_a, pipe_b], weights=[1.0, 0.8], merge="wbf")
res_ens = ens_det(img, conf=0.25)
assert isinstance(res_ens, Detections)
assert len(res_ens) >= 1
assert res_ens.disagreement is not None
assert set(["person", "bicycle", "car", "truck"]).issubset(set(res_ens.class_names))

# 4. Nested odii.tiled(odii.tta(...))
nested = odii.tiled(
    odii.tta(pipe_a, flips=("h",), scales=(1.0,), merge="wbf"),
    tile_size=480,
    overlap=0.2,
    full_image=True,
    merge="wbf",
    batch_size=2,
)
res_nested = nested(img, conf=0.25)
assert isinstance(res_nested, Detections)
assert len(res_nested) >= 1

# 5. Detections.uncertain()
unc = res_ens.uncertain(low=0.20, high=0.60, max_disagreement=0.5)
assert isinstance(unc, Detections)

# 6. QualityGate & TriageResult (ACCEPT, REVIEW, REJECT, ESCALATE)
with tempfile.TemporaryDirectory() as tmp:
    review_dir = Path(tmp) / "review"

    # ACCEPT (all detections above accept_conf)
    clean_pipe = _make_pipe(primary_score=0.9, secondary_score=0.1)
    gate_accept = QualityGate(accept_conf=0.5, review_conf=0.25)
    t_accept = gate_accept(clean_pipe, img, frame_id="clean")
    assert isinstance(t_accept, TriageResult)
    assert t_accept.state == "ACCEPT" and not t_accept.escalated

    # REVIEW (near-miss retained, saves review artifact)
    gate_review = QualityGate(accept_conf=0.5, review_conf=0.25, review_dir=review_dir)
    t_review = gate_review(pipe_a, img, frame_id="near_miss")
    assert t_review.state == "REVIEW"
    assert t_review.detections.near_misses is not None
    assert len(t_review.detections.near_misses) >= 1
    assert (review_dir / "near_miss.jpg").exists()
    assert (review_dir / "near_miss.json").exists()

    # REJECT via InputQualityGate (escalation must not run)
    iqg = InputQualityGate(max_dark_ratio=0.9, action="flag")
    gated_pipe = _make_pipe(quality_gate=iqg)
    esc_called = False

    def _never_called(_img, conf=0.25, iou=None):
        global esc_called
        esc_called = True
        return Detections.empty()

    gate_reject = QualityGate(accept_conf=0.5, review_conf=0.25, escalate_to=_never_called)
    t_reject = gate_reject(gated_pipe, dark_img, frame_id="dark")
    assert t_reject.state == "REJECT"
    assert not t_reject.escalated and not esc_called

    # ESCALATE to odii.tiled
    gate_esc = QualityGate(accept_conf=0.5, review_conf=0.25, escalate_to=tiled_det)
    t_esc = gate_esc(pipe_a, img, frame_id="esc")
    assert t_esc.escalated is True
    assert t_esc.state in ("ACCEPT", "REVIEW")

sys.exit(int("torch" in sys.modules))
"""
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, (
        f"torch was imported or M3 audit failed (rc={proc.returncode}):\n"
        f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
    )
