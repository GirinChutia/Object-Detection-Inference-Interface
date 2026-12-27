from __future__ import annotations

import subprocess
import sys


def test_all_m2_primitives_and_pipeline_never_import_torch():
    code = """
import sys
import numpy as np

from odii import _kernels
from odii.detections import Detections
from odii.pipeline import Pipeline
from odii.post import ClassFilter, SizeFilter, YoloNMS, ZoneFilter, merge_boxes
from odii.pre import CLAHE, ComposePre, InputQualityGate, Letterbox, ROICrop, Windowing
from odii.stages import ModelStage

# 1. Pre-hooks: ROICrop, Windowing, CLAHE, ComposePre
img16 = np.linspace(0, 4095, 120 * 160, dtype=np.uint16).reshape(120, 160)
roi = ROICrop((10, 10, 130, 100))
win = Windowing(mode="percentile", low=1.0, high=99.0)
clahe = CLAHE(clip_limit=2.0, tile_grid_size=(8, 8))
comp = ComposePre([clahe, win, roi])

cropped = roi(img16)
assert cropped.shape == (90, 120)
windowed = win(cropped)
assert windowed.shape == (90, 120, 3) and windowed.dtype == np.uint8
enhanced = clahe(windowed)
assert enhanced.shape == (90, 120, 3) and enhanced.dtype == np.uint8
hooked, offset = comp.apply(img16)
assert hooked.shape == (90, 120, 3) and hooked.dtype == np.uint8
assert offset == (10.0, 10.0)

# 2. InputQualityGate
gate = InputQualityGate(min_blur=1.0, max_dark_ratio=0.99, max_bright_ratio=0.99, min_std=1.0)
qres = gate(hooked)
assert hasattr(qres, "passed") and isinstance(qres.to_dict(), dict)

# 3. Kernel ops: soft_nms, diou_nms, wbf
boxes = np.array(
    [[10, 10, 50, 50], [12, 12, 52, 52], [100, 100, 160, 160]],
    dtype=np.float32,
)
scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
labels = np.array([0, 0, 1], dtype=np.int64)

snms_idx, snms_scores = _kernels.soft_nms(boxes, scores, iou_threshold=0.5, sigma=0.5)
assert snms_idx.dtype == np.int64 and snms_scores.dtype == np.float32
assert len(snms_idx) >= 2

diou_idx = _kernels.diou_nms(boxes, scores, iou_threshold=0.5)
assert diou_idx.dtype == np.int64 and len(diou_idx) >= 1

wbf_boxes, wbf_scores, wbf_labels, wbf_dis = _kernels.wbf(
    [boxes, boxes + 1.0],
    [scores, scores * 0.9],
    [labels, labels],
    iou_threshold=0.55,
)
assert wbf_boxes.shape[1] == 4 and len(wbf_scores) == len(wbf_labels) == len(wbf_dis)
assert len(wbf_boxes) >= 2

# 4. merge_boxes
for method in ("nms", "soft_nms", "diou_nms"):
    m_idx, m_scores = merge_boxes(boxes, scores, labels, iou_threshold=0.45, method=method)
    assert len(m_idx) == len(m_scores) and len(m_idx) >= 1

# 5. Post-filters and Detections.filter
dets = Detections(
    boxes,
    scores,
    labels,
    class_names=["person", "car"],
)
cf = ClassFilter(classes=["person"])
sf = SizeFilter(min_area=500.0, max_area=10000.0)
zf = ZoneFilter(polygons=[[(0, 0), (200, 0), (200, 200), (0, 200)]], mode="center")

assert len(cf(dets)) == 2
assert len(sf(dets)) == 3
assert len(zf(dets)) == 3
filtered = dets.filter(
    min_score={"person": 0.5, "car": 0.5},
    classes=["person", "car"],
    min_area=500.0,
    zones=[[(0, 0), (200, 0), (200, 200), (0, 200)]],
)
assert len(filtered) == 3

# 6. Non-torch Pipeline with M2 hooks, quality gate, class filter, and post_filters
class _DummyModel(ModelStage):
    input_format = "rgb_float01_nchw"
    output_format = "yolo_xywh_obj_cls"
    is_torch = False

    def __call__(self, _x):
        raw = np.zeros((1, 2, 85), dtype=np.float32)
        raw[0, 0, :5] = [100.0, 100.0, 40.0, 50.0, 0.9]
        raw[0, 0, 5] = 0.85
        raw[0, 1, :5] = [200.0, 150.0, 60.0, 40.0, 0.8]
        raw[0, 1, 7] = 0.75
        return raw

pipe = Pipeline(
    pre=Letterbox(640),
    model=_DummyModel(),
    post=YoloNMS(),
    class_names=["person", "bicycle", "car"],
    conf=0.25,
    iou=0.45,
    pre_hooks=[roi, win, clahe],
    quality_gate=gate,
    classes=["person", "car"],
    post_filters=[SizeFilter(min_area=10.0), ZoneFilter([[(0, 0), (160, 0), (160, 120), (0, 120)]])],
)
out = pipe(img16)
assert isinstance(out, Detections)
assert "quality" in out.meta

sys.exit(int("torch" in sys.modules))
"""
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, (
        f"torch was imported or M2 audit failed (rc={proc.returncode}):\n"
        f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
    )
