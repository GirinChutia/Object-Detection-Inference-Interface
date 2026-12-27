"""Exact-match checks: blockwise NMS in numpy_ops must equal the original scalar loop."""

import numpy as np
import pytest

from odii._kernels import numpy_ops


def _old_nms(boxes, scores, iou_threshold):
    b = np.asarray(boxes)
    dtype = np.float64 if b.dtype == np.float64 else np.float32
    b = b.astype(dtype, copy=False)
    s = np.asarray(scores, dtype=dtype)

    if b.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    order = s.argsort()[::-1]
    keep: list[int] = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h

        union = areas[i] + areas[rest] - inter
        safe_union = np.where(union > 0.0, union, 1.0)
        iou = np.where(union > 0.0, inter / safe_union, 0.0)
        order = rest[iou <= iou_threshold]

    return np.asarray(keep, dtype=np.int64)


def _old_batched_nms(boxes, scores, class_ids, iou_threshold):
    b = np.asarray(boxes)
    if b.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    b64 = b.astype(np.float64, copy=False)
    c = np.asarray(class_ids, dtype=np.float64)
    min_coord = float(b64.min())
    max_coord = float(b64.max())
    span = max_coord if min_coord >= 0.0 else (max_coord - min_coord)
    offsets = c * (span + 1.0)
    shifted = b64 + offsets[:, None]
    return _old_nms(shifted, scores, iou_threshold)


def _make_case(n, kind, dtype, tied, seed):
    rng = np.random.default_rng(seed)
    if kind == "sparse":
        xy = rng.uniform(0, 2000, (n, 2))
        wh = rng.uniform(1, 30, (n, 2))
    elif kind == "negative":
        xy = rng.uniform(-60, 40, (n, 2))
        wh = rng.uniform(5, 60, (n, 2))
    else:  # crowded, degenerate, duplicate
        xy = rng.uniform(0, 120, (n, 2))
        wh = rng.uniform(5, 50, (n, 2))
    boxes = np.concatenate([xy, xy + wh], axis=1)
    if kind == "degenerate" and n > 0:
        k = max(1, n // 4)
        boxes[:k, 2] = boxes[:k, 0]  # zero width
        boxes[k : 2 * k, 1] = boxes[k : 2 * k, 3]  # zero height
        boxes[2 * k : 3 * k, 2] = boxes[2 * k : 3 * k, 0] - 3.0  # inverted
    if kind == "duplicate" and n > 1:
        src = rng.integers(0, max(1, n // 3), n)
        boxes = boxes[src].copy()
    scores = rng.random(n)
    if tied:
        scores = np.round(scores, 1)
    return boxes.astype(dtype), scores.astype(dtype)


SIZES = [0, 1, 2, 10, 300, 511, 512, 513, 1500]
KINDS = ["sparse", "crowded", "negative", "degenerate", "duplicate"]
DTYPES = [np.float32, np.float64]
THRESHOLDS = [0.0, 0.3, 0.45, 0.65, 1.0]


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n", SIZES)
def test_nms_matches_reference(n, kind, dtype):
    for tied in (False, True):
        seed = 1000 * n + 10 * KINDS.index(kind) + (1 if tied else 0)
        boxes, scores = _make_case(n, kind, dtype, tied, seed)
        boxes_before, scores_before = boxes.copy(), scores.copy()
        for thr in THRESHOLDS:
            expected = _old_nms(boxes, scores, thr)
            got = numpy_ops.nms(boxes, scores, thr)
            assert got.dtype == np.int64
            np.testing.assert_array_equal(got, expected)
        np.testing.assert_array_equal(boxes, boxes_before)
        np.testing.assert_array_equal(scores, scores_before)


@pytest.mark.parametrize("n_classes", [1, 3, 80])
@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n", SIZES)
def test_batched_nms_matches_reference(n, kind, dtype, n_classes):
    for tied in (False, True):
        seed = 7000 + 1000 * n + 10 * KINDS.index(kind) + (1 if tied else 0) + n_classes
        boxes, scores = _make_case(n, kind, dtype, tied, seed)
        rng = np.random.default_rng(seed + 1)
        base = rng.integers(0, n_classes, n)
        if seed % 2:
            classes = (base - n_classes // 2).astype(np.int64)  # negative ids
        else:
            classes = base.astype(np.float64) if n_classes > 1 else base.astype(np.int32)
        boxes_before, scores_before = boxes.copy(), scores.copy()
        classes_before = classes.copy()
        for thr in THRESHOLDS:
            expected = _old_batched_nms(boxes, scores, classes, thr)
            got = numpy_ops.batched_nms(boxes, scores, classes, thr)
            assert got.dtype == np.int64
            np.testing.assert_array_equal(got, expected)
        np.testing.assert_array_equal(boxes, boxes_before)
        np.testing.assert_array_equal(scores, scores_before)
        np.testing.assert_array_equal(classes, classes_before)


@pytest.mark.parametrize("thr", [-0.5, -1e-9, float("nan")])
def test_nms_unusual_thresholds_match_reference(thr):
    boxes, scores = _make_case(300, "crowded", np.float32, True, 5)
    np.testing.assert_array_equal(numpy_ops.nms(boxes, scores, thr), _old_nms(boxes, scores, thr))
    classes = np.arange(300) % 4
    np.testing.assert_array_equal(
        numpy_ops.batched_nms(boxes, scores, classes, thr),
        _old_batched_nms(boxes, scores, classes, thr),
    )


def test_nms_with_nan_scores_and_boxes_matches_reference():
    boxes, scores = _make_case(600, "crowded", np.float64, False, 9)
    scores[::97] = np.nan
    boxes[::131, 0] = np.nan
    for thr in THRESHOLDS:
        np.testing.assert_array_equal(numpy_ops.nms(boxes, scores, thr), _old_nms(boxes, scores, thr))


def test_empty_inputs_return_int64():
    empty = np.empty((0, 4), dtype=np.float32)
    s = np.empty((0,), dtype=np.float32)
    c = np.empty((0,), dtype=np.int64)
    for out in (numpy_ops.nms(empty, s, 0.5), numpy_ops.batched_nms(empty, s, c, 0.5)):
        assert out.shape == (0,) and out.dtype == np.int64
