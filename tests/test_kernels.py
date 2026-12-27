import subprocess
import sys

import numpy as np

from odii._kernels import BACKEND, batched_nms, box_iou, box_match, nms


def test_kernels_import_does_not_import_torch():
    code = (
        "import sys, numpy as np; from odii._kernels import nms, batched_nms, box_iou, box_match; "
        "b = np.array([[0,0,10,10],[1,1,11,11]], np.float32); "
        "s = np.array([0.9, 0.8], np.float32); "
        "nms(b, s, 0.5); sys.exit(int('torch' in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
    assert BACKEND in ("numpy", "rust")


def test_box_iou_nms_and_box_match():
    a = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], np.float32)
    b = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [90, 90, 100, 100]], np.float32)
    iou = box_iou(a, b)
    assert iou.shape == (2, 3) and iou[0, 0] == 1.0 and iou[0, 2] == 0.0

    scores = np.array([0.9, 0.8, 0.7], np.float32)
    classes = np.array([0, 1, 0], np.int64)
    assert nms(b, scores, 0.5).tolist() == [0, 2]
    assert batched_nms(b, scores, classes, 0.5).tolist() == [0, 1, 2]

    matched, only_a, only_b = box_match(
        a, np.array([0, 0]), b, np.array([0, 0, 0]), iou_threshold=0.5
    )
    assert len(matched) == 1 and matched[0][:2] == (0, 0)
    assert only_a == [1] and only_b == [1, 2]


def test_empty_inputs():
    empty_boxes = np.empty((0, 4), dtype=np.float32)
    one_box = np.array([[0, 0, 10, 10]], dtype=np.float32)
    empty_scores = np.empty((0,), dtype=np.float32)
    empty_classes = np.empty((0,), dtype=np.int64)

    assert box_iou(empty_boxes, empty_boxes).shape == (0, 0)
    assert box_iou(empty_boxes, one_box).shape == (0, 1)
    assert box_iou(one_box, empty_boxes).shape == (1, 0)

    keep_nms = nms(empty_boxes, empty_scores, 0.5)
    assert keep_nms.shape == (0,) and keep_nms.dtype == np.int64

    keep_bnms = batched_nms(empty_boxes, empty_scores, empty_classes, 0.5)
    assert keep_bnms.shape == (0,) and keep_bnms.dtype == np.int64

    matched, only_a, only_b = box_match(empty_boxes, empty_classes, one_box, np.array([0]))
    assert matched == [] and only_a == [] and only_b == [0]

    matched, only_a, only_b = box_match(one_box, np.array([0]), empty_boxes, empty_classes)
    assert matched == [] and only_a == [0] and only_b == []


def test_zero_area_boxes():
    a = np.array([[5, 5, 5, 5], [10, 10, 2, 2], [0, 0, 10, 10]], dtype=np.float32)
    b = np.array([[5, 5, 5, 5], [0, 0, 10, 10]], dtype=np.float32)
    iou = box_iou(a, b)
    assert np.all(np.isfinite(iou))
    assert iou[0, 0] == 0.0
    assert iou[0, 1] == 0.0
    assert iou[1, 1] == 0.0
    assert iou[2, 1] == 1.0


def test_nms_returns_indices_sorted_by_score_descending():
    boxes = np.array(
        [[0, 0, 10, 10], [20, 20, 30, 30], [1, 1, 10, 10], [40, 40, 50, 50]], dtype=np.float32
    )
    scores = np.array([0.2, 0.9, 0.8, 0.5], dtype=np.float32)
    # 1 (0.9) kept; 2 (0.8) kept; 3 (0.5) kept; 0 (0.2) overlaps 2 (IoU=0.81) -> suppressed
    assert nms(boxes, scores, 0.5).tolist() == [1, 2, 3]


def test_batched_nms_suppresses_within_class_only():
    boxes = np.array(
        [
            [0, 0, 10, 10],
            [0, 0, 10, 10],
            [1, 1, 10, 10],
        ],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.85, 0.8], dtype=np.float32)
    classes = np.array([0, 1, 0], dtype=np.int64)
    # index 2 suppressed by index 0 (same class 0), index 1 kept (class 1)
    assert batched_nms(boxes, scores, classes, 0.5).tolist() == [0, 1]


def test_box_match_greedy_highest_iou_same_class():
    # Two same-class boxes in A competing for two boxes in B.
    # A[0] overlaps B[0] perfectly (1.0) and B[1] partially.
    # A[1] overlaps B[1] strongly.
    boxes_a = np.array([[0, 0, 10, 10], [2, 2, 12, 12]], dtype=np.float32)
    classes_a = np.array([1, 1], dtype=np.int64)
    boxes_b = np.array([[0, 0, 10, 10], [3, 3, 13, 13]], dtype=np.float32)
    classes_b = np.array([1, 1], dtype=np.int64)

    matched, only_a, only_b = box_match(boxes_a, classes_a, boxes_b, classes_b, iou_threshold=0.5)
    assert [(i, j) for i, j, _ in matched] == [(0, 0), (1, 1)]
    assert np.isclose(matched[0][2], 1.0)
    assert matched[1][2] >= 0.5
    assert only_a == [] and only_b == []


def test_box_match_respects_class_labels_and_threshold():
    boxes_a = np.array([[0, 0, 10, 10]], dtype=np.float32)
    boxes_b = np.array([[0, 0, 10, 10]], dtype=np.float32)

    # Identical box, different class -> unmatched
    matched, only_a, only_b = box_match(
        boxes_a, np.array([0]), boxes_b, np.array([1]), iou_threshold=0.5
    )
    assert matched == [] and only_a == [0] and only_b == [0]

    # Partial overlap below threshold -> unmatched
    boxes_c = np.array([[5, 0, 15, 10]], dtype=np.float32)  # IoU = 50 / 150 = 1/3
    matched, only_a, only_b = box_match(
        boxes_a, np.array([0]), boxes_c, np.array([0]), iou_threshold=0.5
    )
    assert matched == [] and only_a == [0] and only_b == [0]
