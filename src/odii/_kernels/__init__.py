"""Torch-free geometry and NMS kernels with optional Rust backend."""

from . import numpy_ops as _numpy_ops

try:
    import odii_kernels as _rust

    BACKEND: str = "rust"
    batched_nms = _rust.batched_nms
    box_iou = _rust.box_iou
    box_match = _rust.box_match
    nms = _rust.nms
    soft_nms = getattr(_rust, "soft_nms", _numpy_ops.soft_nms)
    batched_soft_nms = getattr(_rust, "batched_soft_nms", _numpy_ops.batched_soft_nms)
    diou_nms = getattr(_rust, "diou_nms", _numpy_ops.diou_nms)
    batched_diou_nms = getattr(_rust, "batched_diou_nms", _numpy_ops.batched_diou_nms)
    wbf = getattr(_rust, "wbf", _numpy_ops.wbf)
except ImportError:
    batched_nms = _numpy_ops.batched_nms
    box_iou = _numpy_ops.box_iou
    box_match = _numpy_ops.box_match
    nms = _numpy_ops.nms
    soft_nms = _numpy_ops.soft_nms
    batched_soft_nms = _numpy_ops.batched_soft_nms
    diou_nms = _numpy_ops.diou_nms
    batched_diou_nms = _numpy_ops.batched_diou_nms
    wbf = _numpy_ops.wbf

    BACKEND = "numpy"

__all__ = [
    "BACKEND",
    "batched_diou_nms",
    "batched_nms",
    "batched_soft_nms",
    "box_iou",
    "box_match",
    "diou_nms",
    "nms",
    "soft_nms",
    "wbf",
]
