"""Pure-NumPy implementations of box IoU, NMS, batched NMS, and box matching."""

from __future__ import annotations

import numpy as np


def _float_dtype(arr: np.ndarray) -> type[np.floating]:
    return np.float64 if arr.dtype == np.float64 else np.float32


def box_iou(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix of shape ``(N, M)`` for ``xyxy`` boxes."""
    b1 = np.asarray(boxes1)
    b2 = np.asarray(boxes2)
    dtype = np.float64 if (b1.dtype == np.float64 or b2.dtype == np.float64) else np.float32
    b1 = b1.astype(dtype, copy=False)
    b2 = b2.astype(dtype, copy=False)

    n, m = b1.shape[0], b2.shape[0]
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=dtype)

    area1 = np.maximum(0.0, b1[:, 2] - b1[:, 0]) * np.maximum(0.0, b1[:, 3] - b1[:, 1])
    area2 = np.maximum(0.0, b2[:, 2] - b2[:, 0]) * np.maximum(0.0, b2[:, 3] - b2[:, 1])

    lt = np.maximum(b1[:, None, :2], b2[None, :, :2])
    rb = np.minimum(b1[:, None, 2:], b2[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[..., 0] * wh[..., 1]

    union = area1[:, None] + area2[None, :] - inter
    safe_union = np.where(union > 0.0, union, 1.0)
    return np.where(union > 0.0, inter / safe_union, 0.0).astype(dtype, copy=False)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy non-maximum suppression for ``xyxy`` boxes.

    Returns ``int64`` indices of kept boxes ordered by descending score.
    """
    b = np.asarray(boxes)
    dtype = _float_dtype(b)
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


def batched_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float,
) -> np.ndarray:
    """Class-aware NMS by offsetting each class's boxes into a disjoint region."""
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
    return nms(shifted, scores, iou_threshold)


def box_match(
    boxes_a: np.ndarray,
    classes_a: np.ndarray,
    boxes_b: np.ndarray,
    classes_b: np.ndarray,
    iou_threshold: float = 0.5,
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Greedy highest-IoU 1-to-1 matching between two sets of same-class boxes.

    Returns ``(matched_pairs, only_a_indices, only_b_indices)``, where each entry
    in ``matched_pairs`` is ``(idx_a, idx_b, iou)``.
    """
    ba = np.asarray(boxes_a, dtype=np.float32)
    bb = np.asarray(boxes_b, dtype=np.float32)
    ca = np.asarray(classes_a)
    cb = np.asarray(classes_b)

    n_a, n_b = ba.shape[0], bb.shape[0]
    if n_a == 0 or n_b == 0:
        return [], list(range(n_a)), list(range(n_b))

    ious = box_iou(ba, bb)
    valid = (ca[:, None] == cb[None, :]) & (ious >= iou_threshold)
    cand_a, cand_b = np.nonzero(valid)

    matched: list[tuple[int, int, float]] = []
    used_a = np.zeros(n_a, dtype=bool)
    used_b = np.zeros(n_b, dtype=bool)

    if cand_a.size > 0:
        cand_ious = ious[cand_a, cand_b]
        for idx in np.argsort(-cand_ious):
            i = int(cand_a[idx])
            j = int(cand_b[idx])
            if used_a[i] or used_b[j]:
                continue
            used_a[i] = True
            used_b[j] = True
            matched.append((i, j, float(cand_ious[idx])))

    only_a = np.nonzero(~used_a)[0].tolist()
    only_b = np.nonzero(~used_b)[0].tolist()
    return matched, only_a, only_b
