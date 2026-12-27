"""Dispatch helpers for box suppression and fusion kernels."""

from __future__ import annotations

import numpy as np

from odii._kernels import (
    batched_diou_nms,
    batched_nms,
    batched_soft_nms,
    diou_nms,
    nms,
    soft_nms,
)

_VALID_MERGERS = ("nms", "soft_nms", "diou_nms")


def merge_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float = 0.45,
    method: str = "nms",
    agnostic: bool = False,
    sigma: float = 0.5,
    score_threshold: float = 0.001,
) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch NMS, Soft-NMS, or DIoU-NMS and return ``(kept_indices, final_scores)``."""
    if method not in _VALID_MERGERS:
        raise ValueError(
            f"Unknown merger {method!r}. Expected one of {_VALID_MERGERS}."
        )

    b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    s = np.asarray(scores, dtype=np.float32).reshape(-1)
    c = np.asarray(class_ids, dtype=np.int64).reshape(-1)

    if len(b) == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float32)

    if method == "nms":
        idx = nms(b, s, iou_threshold) if agnostic else batched_nms(b, s, c, iou_threshold)
        return idx, s[idx]

    if method == "soft_nms":
        if agnostic:
            return soft_nms(
                b,
                s,
                iou_threshold=iou_threshold,
                sigma=sigma,
                score_threshold=score_threshold,
            )
        return batched_soft_nms(
            b,
            s,
            c,
            iou_threshold=iou_threshold,
            sigma=sigma,
            score_threshold=score_threshold,
        )

    idx = (
        diou_nms(b, s, iou_threshold=iou_threshold)
        if agnostic
        else batched_diou_nms(b, s, c, iou_threshold=iou_threshold)
    )
    return idx, s[idx]


__all__ = ["merge_boxes"]
