"""Torch-free geometry and NMS kernels with optional Rust backend."""

try:
    import odii_kernels as _rust

    BACKEND: str = "rust"
    batched_nms = _rust.batched_nms
    box_iou = _rust.box_iou
    box_match = _rust.box_match
    nms = _rust.nms
except ImportError:
    from .numpy_ops import batched_nms, box_iou, box_match, nms

    BACKEND = "numpy"

__all__ = ["BACKEND", "batched_nms", "box_iou", "box_match", "nms"]
