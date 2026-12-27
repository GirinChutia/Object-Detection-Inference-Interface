"""Helpers for enhancers that wrap other detectors (torch-free).

A wrapped ``Pipeline`` may define things in original-image pixels (ROI crop, zone and
size filters, custom hooks) that are wrong on a flipped, resized or tiled view, and its
network input size is what test-time scales have to change. Everything here works on
shallow copies; the user's detectors are never modified.
"""

from __future__ import annotations

import copy
import math

import numpy as np

from ..detections import Detections
from ..pipeline import Pipeline
from ..post.filters import ClassFilter, SizeFilter, ZoneFilter
from ..pre.hooks import CLAHE, ComposePre, ROICrop, Windowing
from ..pre.quality import InputQualityGate

_PIXEL_HOOKS = (Windowing, CLAHE)


def check_merge_iou(value) -> float | None:
    """``merge_iou`` of an enhancer as a float, or ``None`` to merge at the call's ``iou``."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"merge_iou must be a real number, got {type(value).__name__}")
    out = float(value)
    if not 0.0 <= out <= 1.0:
        raise ValueError(f"merge_iou must be in [0.0, 1.0], got {value!r}")
    return out


def _children(detector) -> list[tuple[str, object]]:
    from .ensemble import EnsemblePipeline
    from .shadow import ShadowPipeline
    from .tiled import TiledPipeline
    from .tta import TTAPipeline

    if isinstance(detector, (TTAPipeline, TiledPipeline)):
        return [("detector", detector.detector)]
    if isinstance(detector, EnsemblePipeline):
        return [("detectors", d) for d in detector.detectors]
    if isinstance(detector, ShadowPipeline):
        return [("primary", detector.primary), ("candidate", detector.candidate)]
    return []


def leaves(detector) -> tuple[list[Pipeline], list[object]]:
    """``(pipelines, opaque_detectors)`` reachable through the enhancers."""
    if isinstance(detector, Pipeline):
        return [detector], []
    children = _children(detector)
    if not children:
        return [], [detector]
    pipes: list[Pipeline] = []
    opaque: list[object] = []
    for _, child in children:
        p, o = leaves(child)
        pipes += p
        opaque += o
    return pipes, opaque


def _has_shadow(detector) -> bool:
    from .shadow import ShadowPipeline

    return isinstance(detector, ShadowPipeline) or any(
        _has_shadow(c) for _, c in _children(detector)
    )


def _map_pipelines(detector, fn):
    """Copy of the wrapper chain with every leaf ``Pipeline`` replaced by ``fn(leaf)``."""
    if isinstance(detector, Pipeline):
        return fn(detector)
    children = _children(detector)
    if not children:
        return detector
    out = copy.copy(detector)
    if children[0][0] == "detectors":
        out.detectors = [_map_pipelines(c, fn) for _, c in children]
    else:
        for attr, child in children:
            setattr(out, attr, _map_pipelines(child, fn))
    return out


# -- spatial hooks and filters ------------------------------------------------


def _is_position_free(hook) -> bool:
    """Fixed level/width windowing maps each pixel the same way wherever it is."""
    if isinstance(hook, Windowing):
        return hook.mode == "level_width"
    return isinstance(hook, _PIXEL_HOOKS)


def _is_spatial(pipe: Pipeline) -> bool:
    """Anything not known to be independent of pixel position.

    Percentile windowing takes its limits from the image it is given, and the quality
    gate scores the whole frame, so neither should run on individual tiles or views.
    """
    return (
        pipe.quality_gate is not None
        or any(not _is_position_free(h) for h in pipe.pre_hooks.hooks)
        or any(type(f) is not ClassFilter for f in pipe.post_filters)
    )


def _signature(pipe: Pipeline) -> str:
    builtin = (ROICrop, Windowing, CLAHE, SizeFilter, ZoneFilter, ClassFilter, InputQualityGate)

    def key(obj):
        if obj is None:
            return None
        return (type(obj).__name__, obj.to_config()) if type(obj) in builtin else id(obj)

    return repr(
        (
            [key(h) for h in pipe.pre_hooks.hooks],
            key(pipe.quality_gate),
            [key(f) for f in pipe.post_filters],
        )
    )


def _strip(pipe: Pipeline) -> Pipeline:
    out = copy.copy(pipe)
    out._pre_hooks = ComposePre([])
    out.quality_gate = None
    out.post_filters = ()
    return out


def lift_spatial(detector) -> tuple[object, Pipeline | None]:
    """Split ``detector`` into ``(detector_for_views, frame_pipeline)``.

    When a wrapped pipeline has position-dependent hooks or filters, all of its hooks,
    quality gate and post filters are removed from the copy used on the views; the
    caller applies ``frame_pipeline``'s once, in original-image coordinates, with
    :func:`prepare_frame` and :func:`finish_frame`. Otherwise ``frame_pipeline`` is None.
    """
    pipes, opaque = leaves(detector)
    if not any(_is_spatial(p) for p in pipes):
        return detector, None
    if _has_shadow(detector):
        raise ValueError(
            "Cannot wrap a shadow() detector that has ROI, percentile Windowing, zone/size "
            "filters or custom hooks "
            "in tta()/tiled(); wrap the enhancers in shadow() instead."
        )
    if opaque or len({_signature(p) for p in pipes}) > 1:
        raise ValueError(
            "tta()/tiled() around several detectors needs them to share the same pre_hooks, "
            "quality_gate and post_filters (they apply to the whole image). Wrap each "
            "detector in tta()/tiled() and ensemble the results instead."
        )
    return _map_pipelines(detector, _strip), pipes[0]


def prepare_frame(frame: Pipeline, image):
    """``(image, roi_offset, quality_meta, rejected)`` as ``frame`` would prepare it."""
    has_windowing, roi_hooks, other_hooks = frame._split_hooks()
    img, offset, quality, rejected = frame._prepare_image(image, has_windowing, roi_hooks)
    if not rejected:
        for hook in other_hooks:
            img = hook(img)
    return img, offset, quality, rejected


def finish_frame(
    frame: Pipeline, det: Detections, offset: tuple[float, float], quality: dict | None
) -> Detections:
    ox, oy = offset
    if (ox != 0.0 or oy != 0.0) and len(det) > 0:
        det.xyxy[:, [0, 2]] += ox
        det.xyxy[:, [1, 3]] += oy
    if quality is not None:
        det.meta["quality"] = quality
    for post_filter in frame.post_filters:
        det = post_filter(det)
    return det


def rejected_result(names: list[str], quality: dict) -> Detections:
    det = Detections.empty(names)
    det.meta["quality"] = quality
    return det


# -- test-time input scaling --------------------------------------------------


def _scale_pipeline(pipe: Pipeline, scale: float) -> Pipeline:
    from ..models.detr import DetrPreprocessor
    from ..models.fasterrcnn import ShortestEdgeResize
    from ..models.yolov4 import StretchResize
    from ..models.yolox import YoloxPreprocessor
    from ..pre.letterbox import Letterbox

    pre = pipe.pre
    known = (
        Letterbox,
        YoloxPreprocessor,
        StretchResize,
        DetrPreprocessor,
        ShortestEdgeResize,
    )
    if not isinstance(pre, known):
        raise ValueError(  # noqa: TRY004 - a configuration error, like the ONNX case below
            f"tta(scales=...) cannot change the input size of {type(pre).__name__}; "
            "use scales=(1.0,)."
        )
    session = None if pipe.model.is_torch else getattr(pipe.model, "session", None)
    if session is not None:
        shape = session.get_inputs()[0].shape
        if any(isinstance(d, int) for d in shape[2:4]):
            raise ValueError(
                f"tta(scales=...) needs a variable input size, but this ONNX model is fixed "
                f"at {shape[2:4]}; use scales=(1.0,)."
            )

    stride = int(getattr(pre, "stride", 32))

    def resized(v: int) -> int:
        return max(stride, math.floor(v * scale / stride + 0.5) * stride)

    if isinstance(pre, ShortestEdgeResize):
        # the short side can be any length; padding takes care of the stride
        size = max(stride, round(pre.size * scale))
    elif isinstance(pre, StretchResize):
        size = (resized(pre.height), resized(pre.width))
    elif isinstance(pre.size, (tuple, list)):
        size = (resized(pre.size[0]), resized(pre.size[1]))
    else:
        size = resized(pre.size)
    min_size = getattr(pre, "min_size", None)
    if min_size is not None and min(size) < min_size:
        raise ValueError(
            f"tta(scales=...): scale {scale:g} makes the input {size[0]}x{size[1]}, but "
            f"this model needs at least {min_size}."
        )
    new = copy.copy(pre)
    new.size = size
    out = copy.copy(pipe)
    out._pre = new
    return out


def scale_detector(detector, scale: float):
    """``detector`` with its network input scaled by ``scale``.

    Returns ``None`` when it wraps no ``Pipeline`` at all: the caller then resizes the
    image, the only thing an opaque detector can be given.
    """
    if scale == 1.0:
        return detector
    pipes, opaque = leaves(detector)
    if not pipes:
        return None
    if opaque or _has_shadow(detector):
        raise ValueError(
            "tta(scales=...) cannot scale a detector mix containing a custom (non-Pipeline) "
            "detector or shadow(); use scales=(1.0,)."
        )
    return _map_pipelines(detector, lambda p: _scale_pipeline(p, scale))
