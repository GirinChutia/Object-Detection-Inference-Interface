"""Pure-NumPy implementations of box IoU, NMS, fusion kernels, and box matching."""

from __future__ import annotations

from collections.abc import Sequence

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


_NMS_BLOCK = 512
_NMS_CHUNK_ELEMS = 1 << 20


def _pair_iou(
    ax1: np.ndarray,
    ay1: np.ndarray,
    ax2: np.ndarray,
    ay2: np.ndarray,
    aa: np.ndarray,
    bx1: np.ndarray,
    by1: np.ndarray,
    bx2: np.ndarray,
    by2: np.ndarray,
    ba: np.ndarray,
) -> np.ndarray:
    """IoU matrix ``(len(a), len(b))`` using the same arithmetic as the scalar NMS loop."""
    xx1 = np.maximum(ax1[:, None], bx1[None, :])
    yy1 = np.maximum(ay1[:, None], by1[None, :])
    xx2 = np.minimum(ax2[:, None], bx2[None, :])
    yy2 = np.minimum(ay2[:, None], by2[None, :])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    union = aa[:, None] + ba[None, :] - inter
    safe_union = np.where(union > 0.0, union, 1.0)
    return np.where(union > 0.0, inter / safe_union, 0.0)


def _greedy_keep(
    x1: np.ndarray,
    y1: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
    areas: np.ndarray,
    iou_threshold: float,
) -> np.ndarray:
    """Greedy NMS over boxes already in score order. Returns a boolean keep mask.

    Blocks of candidates are suppressed internally with one IoU matrix, then the
    kept boxes are applied to the remaining candidates in bounded chunks.
    """
    m = x1.shape[0]
    keep = np.zeros(m, dtype=bool)
    idx = np.arange(m)
    while idx.size > 0:
        head = idx[:_NMS_BLOCK]
        hx1, hy1, hx2, hy2, ha = x1[head], y1[head], x2[head], y2[head], areas[head]
        ok = _pair_iou(hx1, hy1, hx2, hy2, ha, hx1, hy1, hx2, hy2, ha) <= iou_threshold
        alive = np.ones(head.size, dtype=bool)
        kept_pos = []
        for i in range(head.size):
            if alive[i]:
                kept_pos.append(i)
                alive[i + 1 :] &= ok[i, i + 1 :]
        kept_pos = np.asarray(kept_pos, dtype=np.intp)
        keep[head[kept_pos]] = True

        rest = idx[head.size :]
        if rest.size > 0:
            kx1, ky1, kx2, ky2, ka = hx1[kept_pos], hy1[kept_pos], hx2[kept_pos], hy2[kept_pos], ha[kept_pos]
            chunk = max(1, _NMS_CHUNK_ELEMS // kept_pos.size)
            hit = np.zeros(rest.size, dtype=bool)
            for s0 in range(0, rest.size, chunk):
                r = rest[s0 : s0 + chunk]
                iou = _pair_iou(kx1, ky1, kx2, ky2, ka, x1[r], y1[r], x2[r], y2[r], areas[r])
                hit[s0 : s0 + chunk] = (~(iou <= iou_threshold)).any(axis=0)
            idx = rest[~hit]
        else:
            idx = rest
    return keep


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
    keep = _greedy_keep(x1[order], y1[order], x2[order], y2[order], areas[order], iou_threshold)
    return order[keep].astype(np.int64, copy=False)


def batched_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float,
) -> np.ndarray:
    """Class-aware NMS: suppression only happens between boxes of the same class."""
    b = np.asarray(boxes)
    if b.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    b64 = b.astype(np.float64, copy=False)
    s = np.asarray(scores, dtype=np.float64)
    c = np.asarray(class_ids)

    x1, y1, x2, y2 = b64[:, 0], b64[:, 1], b64[:, 2], b64[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    order = s.argsort()[::-1]
    if not iou_threshold >= 0.0:
        # Cross-class IoU is 0, which a negative or NaN threshold never accepts.
        return order[:1].astype(np.int64, copy=False)

    x1o, y1o, x2o, y2o, ao = x1[order], y1[order], x2[order], y2[order], areas[order]
    c_ord = c[order]
    perm = np.argsort(c_ord, kind="stable")
    c_sorted = c_ord[perm]
    bounds = np.flatnonzero(c_sorted[1:] != c_sorted[:-1]) + 1
    starts = [0, *bounds.tolist()]
    ends = [*bounds.tolist(), perm.size]

    keep = np.zeros(order.size, dtype=bool)
    for st, en in zip(starts, ends):
        if en - st == 1:
            keep[perm[st]] = True
            continue
        pos = perm[st:en]
        local = _greedy_keep(x1o[pos], y1o[pos], x2o[pos], y2o[pos], ao[pos], iou_threshold)
        keep[pos[local]] = True
    return order[keep].astype(np.int64, copy=False)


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


def _iou_one_to_many(
    x1_i: float,
    y1_i: float,
    x2_i: float,
    y2_i: float,
    area_i: float,
    x1_r: np.ndarray,
    y1_r: np.ndarray,
    x2_r: np.ndarray,
    y2_r: np.ndarray,
    area_r: np.ndarray,
) -> np.ndarray:
    """Compute IoU between a single ``xyxy`` box and arrays of ``xyxy`` boxes."""
    xx1 = np.maximum(x1_i, x1_r)
    yy1 = np.maximum(y1_i, y1_r)
    xx2 = np.minimum(x2_i, x2_r)
    yy2 = np.minimum(y2_i, y2_r)

    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    union = area_i + area_r - inter
    safe_union = np.where(union > 0.0, union, 1.0)
    return np.where(union > 0.0, inter / safe_union, 0.0)


def soft_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.5,
    sigma: float = 0.5,
    score_threshold: float = 0.001,
    method: str = "gaussian",
) -> tuple[np.ndarray, np.ndarray]:
    """Soft-NMS for ``xyxy`` boxes with Gaussian or linear score decay.

    Returns ``(kept_indices_int64, decayed_scores_float32)`` ordered by
    descending decayed score.
    """
    if method not in ("gaussian", "linear"):
        raise ValueError(f"Unsupported soft_nms method: {method!r}. Expected 'gaussian' or 'linear'.")
    if method == "gaussian" and sigma <= 0.0:
        raise ValueError(f"sigma must be > 0 for gaussian soft_nms, got {sigma!r}.")

    b = np.asarray(boxes, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    if b.shape[0] == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float32)

    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    rem_idx = np.arange(b.shape[0], dtype=np.int64)
    rem_scores = s.copy()

    keep_idx: list[int] = []
    keep_scores: list[float] = []

    while rem_idx.size > 0:
        best_pos = int(np.argmax(rem_scores))
        best_score = float(rem_scores[best_pos])
        if best_score < score_threshold:
            break

        i = int(rem_idx[best_pos])
        keep_idx.append(i)
        keep_scores.append(best_score)

        if rem_idx.size == 1:
            break

        if best_pos != 0:
            rem_idx[0], rem_idx[best_pos] = rem_idx[best_pos], rem_idx[0]
            rem_scores[0], rem_scores[best_pos] = rem_scores[best_pos], rem_scores[0]

        rest_idx = rem_idx[1:]
        rest_scores = rem_scores[1:]

        iou = _iou_one_to_many(
            float(x1[i]),
            float(y1[i]),
            float(x2[i]),
            float(y2[i]),
            float(areas[i]),
            x1[rest_idx],
            y1[rest_idx],
            x2[rest_idx],
            y2[rest_idx],
            areas[rest_idx],
        )

        if method == "gaussian":
            decay = np.exp(-(iou * iou) / sigma)
        else:
            decay = np.where(iou >= iou_threshold, 1.0 - iou, 1.0)

        updated = rest_scores * decay
        alive = updated >= score_threshold
        rem_idx = rest_idx[alive]
        rem_scores = updated[alive]

    return np.asarray(keep_idx, dtype=np.int64), np.asarray(keep_scores, dtype=np.float32)


def batched_soft_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float = 0.5,
    sigma: float = 0.5,
    score_threshold: float = 0.001,
    method: str = "gaussian",
) -> tuple[np.ndarray, np.ndarray]:
    """Class-aware Soft-NMS executed independently per class ID."""
    if method not in ("gaussian", "linear"):
        raise ValueError(f"Unsupported soft_nms method: {method!r}. Expected 'gaussian' or 'linear'.")
    if method == "gaussian" and sigma <= 0.0:
        raise ValueError(f"sigma must be > 0 for gaussian soft_nms, got {sigma!r}.")

    b = np.asarray(boxes)
    if b.shape[0] == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float32)

    s = np.asarray(scores)
    c = np.asarray(class_ids)

    idx_parts: list[np.ndarray] = []
    score_parts: list[np.ndarray] = []
    for cls_id in np.unique(c):
        mask = np.nonzero(c == cls_id)[0]
        local_idx, local_scores = soft_nms(
            b[mask],
            s[mask],
            iou_threshold=iou_threshold,
            sigma=sigma,
            score_threshold=score_threshold,
            method=method,
        )
        if local_idx.size > 0:
            idx_parts.append(mask[local_idx])
            score_parts.append(local_scores)

    if not idx_parts:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float32)

    all_idx = np.concatenate(idx_parts).astype(np.int64, copy=False)
    all_scores = np.concatenate(score_parts).astype(np.float32, copy=False)
    order = np.argsort(-all_scores, kind="stable")
    return all_idx[order], all_scores[order]


def diou_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.5,
) -> np.ndarray:
    """Distance-IoU greedy non-maximum suppression for ``xyxy`` boxes.

    Suppresses candidates whose ``IoU - rho^2 / c^2 > iou_threshold``.
    Returns ``int64`` indices of kept boxes ordered by descending score.
    """
    b = np.asarray(boxes, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    if b.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5

    order = np.argsort(-s, kind="stable")
    keep: list[int] = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        rest = order[1:]
        iou = _iou_one_to_many(
            float(x1[i]),
            float(y1[i]),
            float(x2[i]),
            float(y2[i]),
            float(areas[i]),
            x1[rest],
            y1[rest],
            x2[rest],
            y2[rest],
            areas[rest],
        )

        rho2 = (cx[i] - cx[rest]) ** 2 + (cy[i] - cy[rest]) ** 2
        ex1 = np.minimum(x1[i], x1[rest])
        ey1 = np.minimum(y1[i], y1[rest])
        ex2 = np.maximum(x2[i], x2[rest])
        ey2 = np.maximum(y2[i], y2[rest])
        c2 = np.maximum(0.0, ex2 - ex1) ** 2 + np.maximum(0.0, ey2 - ey1) ** 2
        safe_c2 = np.where(c2 > 0.0, c2, 1.0)
        diou = iou - np.where(c2 > 0.0, rho2 / safe_c2, 0.0)

        order = rest[diou <= iou_threshold]

    return np.asarray(keep, dtype=np.int64)


def batched_diou_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float = 0.5,
) -> np.ndarray:
    """Class-aware DIoU-NMS executed independently per class ID."""
    b = np.asarray(boxes)
    if b.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    s = np.asarray(scores, dtype=np.float64)
    c = np.asarray(class_ids)

    idx_parts: list[np.ndarray] = []
    for cls_id in np.unique(c):
        mask = np.nonzero(c == cls_id)[0]
        local_keep = diou_nms(b[mask], s[mask], iou_threshold=iou_threshold)
        if local_keep.size > 0:
            idx_parts.append(mask[local_keep])

    if not idx_parts:
        return np.empty((0,), dtype=np.int64)

    all_idx = np.concatenate(idx_parts).astype(np.int64, copy=False)
    order = np.argsort(-s[all_idx], kind="stable")
    return all_idx[order]


def wbf(
    boxes_list: Sequence[np.ndarray],
    scores_list: Sequence[np.ndarray],
    labels_list: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
    iou_threshold: float = 0.55,
    skip_box_thr: float = 0.0,
    conf_type: str = "avg",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Weighted Boxes Fusion (WBF) with per-cluster disagreement scores.

    Returns ``(boxes, scores, labels, disagreement)`` with shapes ``(M, 4)``,
    ``(M,)``, ``(M,)``, ``(M,)`` and dtypes ``(float32, float32, int64, float32)``.
    ``disagreement`` is ``clip(0.5 * (1 - m / K) + 0.5 * (1 - mean_cluster_iou), 0.0, 1.0)``
    where ``m`` is the number of unique source passes contributing to a cluster
    and ``K = len(boxes_list)``. Each pass counts once per cluster, with its best box.
    """
    if conf_type not in ("avg", "max"):
        raise ValueError(f"Unsupported wbf conf_type: {conf_type!r}. Expected 'avg' or 'max'.")

    k = len(boxes_list)
    if len(scores_list) != k or len(labels_list) != k:
        raise ValueError(
            "boxes_list, scores_list, and labels_list must have the same length, "
            f"got {k}, {len(scores_list)}, {len(labels_list)}."
        )

    if weights is None:
        w = np.ones(k, dtype=np.float64)
    else:
        if len(weights) != k:
            raise ValueError(f"weights length ({len(weights)}) must match boxes_list length ({k}).")
        w = np.asarray(weights, dtype=np.float64)
        if np.any(w < 0):
            raise ValueError("weights must be non-negative.")

    if k == 0:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float32),
        )

    total_weight = float(np.sum(w))
    max_weight = float(np.max(w))

    all_boxes: list[np.ndarray] = []
    all_w_scores: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_sources: list[np.ndarray] = []

    for src_idx in range(k):
        b = np.asarray(boxes_list[src_idx], dtype=np.float64)
        s = np.asarray(scores_list[src_idx], dtype=np.float64)
        lbl = np.asarray(labels_list[src_idx], dtype=np.int64)
        if b.shape[0] == 0:
            continue
        keep = s >= skip_box_thr
        if not np.any(keep):
            continue
        bk = b[keep]
        sk = s[keep]
        all_boxes.append(bk)
        all_w_scores.append(sk * w[src_idx])
        all_labels.append(lbl[keep])
        all_sources.append(np.full(bk.shape[0], src_idx, dtype=np.int64))

    if not all_boxes:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float32),
        )

    boxes_cat = np.concatenate(all_boxes, axis=0)
    w_scores_cat = np.concatenate(all_w_scores, axis=0)
    labels_cat = np.concatenate(all_labels, axis=0)
    sources_cat = np.concatenate(all_sources, axis=0)

    out_boxes: list[np.ndarray] = []
    out_scores: list[float] = []
    out_labels: list[int] = []
    out_disagree: list[float] = []

    for cls_id in np.unique(labels_cat):
        cls_mask = np.nonzero(labels_cat == cls_id)[0]
        cls_order = cls_mask[np.argsort(-w_scores_cat[cls_mask], kind="stable")]

        n_cls = cls_order.size
        fused_arr = np.empty((n_cls, 4), dtype=np.float64)
        fused_areas = np.empty(n_cls, dtype=np.float64)
        sum_w_score = np.zeros(n_cls, dtype=np.float64)
        sum_w_box = np.zeros((n_cls, 4), dtype=np.float64)
        max_w_score = np.zeros(n_cls, dtype=np.float64)
        cluster_boxes: list[list[np.ndarray]] = []
        cluster_sources: list[set[int]] = []
        num_clusters = 0

        for idx in cls_order:
            box = boxes_cat[idx]
            ws = float(w_scores_cat[idx])
            src = int(sources_cat[idx])
            bx1, by1, bx2, by2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            b_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

            best_cluster = -1
            if num_clusters > 0:
                ious = _iou_one_to_many(
                    bx1,
                    by1,
                    bx2,
                    by2,
                    b_area,
                    fused_arr[:num_clusters, 0],
                    fused_arr[:num_clusters, 1],
                    fused_arr[:num_clusters, 2],
                    fused_arr[:num_clusters, 3],
                    fused_areas[:num_clusters],
                )
                cand = int(np.argmax(ious))
                if float(ious[cand]) > iou_threshold:
                    best_cluster = cand

            if best_cluster == -1:
                c = num_clusters
                num_clusters += 1
                sum_w_score[c] = ws
                sum_w_box[c] = box * ws
                max_w_score[c] = ws
                fused_arr[c] = box
                fused_areas[c] = b_area
                cluster_boxes.append([box])
                cluster_sources.append({src})
            else:
                c = best_cluster
                if src in cluster_sources[c]:
                    # one vote per pass: its best box is already in (scores are descending).
                    # Models without NMS repeat boxes, which would inflate the score.
                    continue
                sum_w_score[c] += ws
                sum_w_box[c] += box * ws
                max_w_score[c] = max(max_w_score[c], ws)
                cluster_boxes[c].append(box)
                cluster_sources[c].add(src)
                if sum_w_score[c] > 0.0:
                    fb = sum_w_box[c] / sum_w_score[c]
                else:
                    fb = np.mean(cluster_boxes[c], axis=0)
                fused_arr[c] = fb
                fused_areas[c] = max(0.0, float(fb[2] - fb[0])) * max(0.0, float(fb[3] - fb[1]))

        for c in range(num_clusters):
            fb = fused_arr[c]
            members = np.asarray(cluster_boxes[c], dtype=np.float64)
            member_ious = box_iou(members, fb[None, :])[:, 0]
            mean_iou = float(np.mean(member_ious))
            m = len(cluster_sources[c])
            disagree = float(np.clip(0.5 * (1.0 - m / k) + 0.5 * (1.0 - mean_iou), 0.0, 1.0))

            if conf_type == "avg":
                score = float(np.clip(sum_w_score[c] / total_weight, 0.0, 1.0)) if total_weight > 0.0 else 0.0
            else:
                score = float(max_w_score[c] / max_weight) if max_weight > 0.0 else 0.0

            out_boxes.append(fb)
            out_scores.append(score)
            out_labels.append(int(cls_id))
            out_disagree.append(disagree)

    scores_arr = np.asarray(out_scores, dtype=np.float32)
    order = np.argsort(-scores_arr, kind="stable")
    return (
        np.asarray(out_boxes, dtype=np.float32)[order],
        scores_arr[order],
        np.asarray(out_labels, dtype=np.int64)[order],
        np.asarray(out_disagree, dtype=np.float32)[order],
    )
