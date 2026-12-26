from __future__ import annotations

import subprocess
import sys


def test_all_builtin_pre_post_kernels_and_diff_never_import_torch():
    code = """
import sys
import numpy as np

import odii
from odii import diff as odii_diff
from odii.eval.diff import diff
from odii import _kernels
from odii.detections import Detections
from odii.pre import Letterbox
from odii.post import YoloNMS
from odii.models.fasterrcnn import FasterRCNNPostprocessor, ShortestEdgeResize
from odii.models.yolox import YoloxPreprocessor, YoloxPostprocessor
from odii.models.yolov4 import StretchResize

assert odii_diff is diff

img = np.zeros((120, 160, 3), dtype=np.uint8)

# Execute every built-in preprocessor on NumPy input
pre_results = {}
for name, pre in (
    ("letterbox", Letterbox(640)),
    ("yolox", YoloxPreprocessor(640)),
    ("yolov4", StretchResize(416, 416)),
    ("fasterrcnn", ShortestEdgeResize(320, 640)),
):
    x, meta = pre(img)
    assert isinstance(x, np.ndarray), f"{name} returned {type(x)}"
    pre_results[name] = meta

# Synthetic YOLO (1, N, 85) prediction with two high-confidence boxes
yolo_raw = np.zeros((1, 2, 85), dtype=np.float32)
yolo_raw[0, 0, :5] = [100.0, 100.0, 40.0, 50.0, 0.9]
yolo_raw[0, 0, 5] = 0.85
yolo_raw[0, 1, :5] = [200.0, 150.0, 60.0, 30.0, 0.8]
yolo_raw[0, 1, 7] = 0.75

frcnn_raw = (np.zeros((1, 1, 2), np.float32), np.zeros((1, 1, 2, 4), np.float32))
frcnn_raw[0][0, 0, 1] = 0.9
frcnn_raw[1][0, 0, 1] = [10.0, 10.0, 80.0, 90.0]

# Execute every built-in postprocessor on NumPy inputs
for name, post, raw, meta in (
    ("yolo_nms", YoloNMS(), yolo_raw, pre_results["letterbox"]),
    ("yolox", YoloxPostprocessor(), yolo_raw, pre_results["yolox"]),
    ("fasterrcnn", FasterRCNNPostprocessor(1), frcnn_raw, pre_results["fasterrcnn"]),
):
    det = post(raw, meta, conf=0.25, iou=0.45)
    assert isinstance(det, Detections), f"{name} returned {type(det)}"
    assert len(det) >= 1, f"{name} produced no detections"

# Exercise kernel helpers directly
boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
classes = np.array([0, 0, 1], dtype=np.int64)
assert _kernels.nms(boxes, scores, 0.5).tolist() == [0, 2]
assert _kernels.batched_nms(boxes, scores, classes, 0.5).tolist() == [0, 2]

# Exercise diff with two torch-free callable detectors
d1 = Detections(boxes[:2], scores[:2], classes[:2])
d2 = Detections(boxes[:2], scores[:2], classes[:2])
report = diff(lambda _im: d1, lambda _im: d2, [img])
assert report.total_matched == 2
assert report.miss_rate == 0.0

sys.exit(int("torch" in sys.modules))
"""
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, (
        f"torch was imported or audit failed (rc={proc.returncode}):\n"
        f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
    )
