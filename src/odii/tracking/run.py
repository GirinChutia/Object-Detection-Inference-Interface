"""`odii.track`: stream a source through a detector and give every object a stable id.

numpy only at import time: importing this module never imports torch.
"""

from __future__ import annotations

import numbers
from collections.abc import Iterator, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from odii import registry
from odii.io.stream import FrameResult, stream
from odii.pipeline import _display_image as _pipeline_display_image
from odii.pre.hooks import Windowing
from odii.tracking.tracker import Tracker


def _find_windowing(detector: Any, _seen: set[int] | None = None) -> Windowing | None:
    """Locate the first ``Windowing`` pre-hook inside ``detector`` or nested wrappers."""
    if detector is None:
        return None
    if _seen is None:
        _seen = set()
    obj_id = id(detector)
    if obj_id in _seen:
        return None
    _seen.add(obj_id)
    pre_hooks = getattr(detector, "pre_hooks", None)
    if isinstance(pre_hooks, Windowing):
        return pre_hooks
    hooks = getattr(pre_hooks, "hooks", None)
    if isinstance(hooks, (list, tuple)):
        found = next((h for h in hooks if isinstance(h, Windowing)), None)
        if found is not None:
            return found
    for attr in ("detector", "primary"):
        inner = getattr(detector, attr, None)
        if inner is not None:
            found = _find_windowing(inner, _seen)
            if found is not None:
                return found
    inners = getattr(detector, "detectors", None)
    if isinstance(inners, (list, tuple)):
        for inner in inners:
            found = _find_windowing(inner, _seen)
            if found is not None:
                return found
    return None


def _display_image(detector: Any, image: np.ndarray) -> np.ndarray:
    """8-bit BGR version of a loaded image, unwrapping enhancer wrappers for ``Windowing``."""
    if image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3:
        return image
    window = _find_windowing(detector)
    if window is not None:
        return window(image)
    return _pipeline_display_image(detector, image)


def _is_dfine(detector: Any) -> bool:
    """True if ``detector`` is D-FINE, or wraps nothing but D-FINE."""
    members = getattr(detector, "detectors", None)
    if isinstance(members, (list, tuple)) and members:
        return all(_is_dfine(d) for d in members)
    for attr in ("detector", "primary"):
        inner = getattr(detector, attr, None)
        if inner is not None and inner is not detector:
            return _is_dfine(inner)
    name = getattr(detector, "model_name", None)
    if name is not None:
        try:
            family = registry.resolve(str(name)).metadata.get("family")
        except KeyError:
            return False
        if family is not None:
            return family == "dfine"
    # No name (the usual case, bundles included): D-FINE is the only DETR-style model
    # that takes PIL-resized input without ImageNet normalisation.
    pre = getattr(detector, "pre", None)
    post = getattr(detector, "post", None)
    return (
        getattr(post, "input_format", None) == "detr_logits_cxcywh"
        and getattr(pre, "resize", None) == "pil"
        and getattr(pre, "normalize", None) is False
    )


def _tracked(
    frames: Iterator[FrameResult], tracker: Tracker, detector: Any, reused: bool
) -> Iterator[FrameResult]:
    try:
        for frame in frames:
            image = None
            if tracker.kind == "botsort":
                image = frame.image
                if image.dtype.kind != "f" and image.dtype not in (np.uint8, np.uint16):
                    image = _display_image(detector, image)  # e.g. int16 medical frames
            try:
                detections = tracker.update(
                    frame.detections, timestamp=frame.timestamp, image=image
                )
            except ValueError as e:
                if reused and "timestamp" in str(e):
                    raise ValueError(
                        f"{e} This Tracker still holds the frames it saw before; "
                        "call tracker.reset() before tracking a new video."
                    ) from e
                raise
            yield replace(frame, detections=detections)
    finally:
        close = getattr(frames, "close", None)  # max_frames=0 gives a plain iterator
        if close is not None:
            close()  # stops the reader thread


def track(
    detector: Any,
    source: Any,
    *,
    tracker: str | Tracker = "bytetrack",
    conf: float | None = None,
    low_conf: float | None = None,
    lost_seconds: float | None = None,
    fps: float | None = None,
    class_groups: Sequence[Sequence[str | int]] | str | None = None,
    iou: float | None = None,
    batch_size: int = 1,
    prefetch: int = 4,
    drop_frames: bool = False,
    reconnect: bool = True,
    max_reconnects: int = 5,
    reconnect_delay: float = 0.5,
    max_frames: int | None = None,
) -> Iterator[FrameResult]:
    """Stream frames from ``source`` and follow each detected object across them.

    Yields the :class:`~odii.io.stream.FrameResult` of :func:`~odii.io.stream.stream`
    with ``detections`` replaced by the tracked ones (``track_ids`` set). Every other
    field is unchanged, so ``latency_ms`` is detector time and excludes tracking.

    The detector runs at ``conf=low_conf``, because weak boxes keep tracks alive. This
    overrides the detector's own threshold, per-class ones included. Its class filters,
    post filters and quality gate still apply.

    Args:
        detector: A ``Pipeline``, an enhancer wrapping one, or any detector that
            :func:`~odii.io.stream.stream` accepts.
        source: Any source :func:`~odii.io.stream.stream` accepts.
        tracker: ``"bytetrack"``, ``"cbiou"``, ``"botsort"``, or a
            :class:`~odii.Tracker`. An instance keeps its own settings and its state
            after the stream ends; call ``reset()`` before a new video. ``conf``,
            ``low_conf``, ``lost_seconds``, ``fps`` and ``class_groups`` cannot be
            given with it.
        conf: Lowest score of a strong box. Defaults to 0.5 for D-FINE (for an
            ensemble, only if every member is D-FINE) and 0.4 for everything else.
        low_conf: Weak boxes score above this. Defaults to 0.1, or ``conf`` if lower.
        lost_seconds: A track unseen for longer than this is dropped. Defaults to 1.
        fps: Frame rate assumed for frames without a timestamp (images, folders,
            sequences). Defaults to 30.
        class_groups: Classes that can share a track, such as
            ``[["car", "truck"]]``, or ``"all"``; see :class:`~odii.Tracker`. Boxes
            keep their own class, so one track id can change label. An unknown name
            raises here if the detector has ``class_names``, else at the first frame.

    The remaining arguments are passed to :func:`~odii.io.stream.stream`.
    """
    settings = {
        "conf": conf,
        "low_conf": low_conf,
        "lost_seconds": lost_seconds,
        "fps": fps,
        "class_groups": class_groups,
    }
    reused = isinstance(tracker, Tracker)
    if reused:
        given = [name for name, value in settings.items() if value is not None]
        if given:
            raise ValueError(
                f"{', '.join(given)} cannot be given with a Tracker instance; "
                "set them on the Tracker."
            )
    else:
        if conf is None:
            settings["conf"] = conf = 0.5 if _is_dfine(detector) else 0.4
        if low_conf is None and isinstance(conf, numbers.Real):
            settings["low_conf"] = min(0.1, conf)
        tracker = Tracker(tracker, **{k: v for k, v in settings.items() if v is not None})
    names = getattr(detector, "class_names", None)
    if names and isinstance(tracker.class_groups, tuple):
        tracker._group_lookup(names)  # an unknown name raises now, not mid-stream

    frames = stream(
        detector,
        source,
        conf=tracker.low_conf,
        iou=iou,
        batch_size=batch_size,
        prefetch=prefetch,
        drop_frames=drop_frames,
        reconnect=reconnect,
        max_reconnects=max_reconnects,
        reconnect_delay=reconnect_delay,
        max_frames=max_frames,
    )
    return _tracked(frames, tracker, detector, reused)


__all__ = ["track"]
