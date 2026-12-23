"""Public tracker: turns per-frame detections into detections with stable ids."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence

import numpy as np

from odii.detections import Detections
from odii.post.filters import _resolve_class_set
from odii.tracking._camera import CameraMotion, check_image
from odii.tracking._engine import Engine

_FRAME_RATE = 30.0  # the engine counts time in frames of 1/30 s

_BUFFERS = {
    "bytetrack": (0.0,),
    "cbiou": (0.3, 0.5),
    "botsort": (0.0,),
}

# Engine class id of the first class group; far below any real class id.
_GROUP_ID = np.iinfo(np.int64).min


def _check_groups(groups: object) -> str | tuple[tuple[str | int, ...], ...] | None:
    """Validate ``class_groups`` and copy it into tuples."""
    if groups is None:
        return None
    shape = 'a list of class groups, such as [["car", "truck"]], or "all"'
    if isinstance(groups, str):
        if groups == "all":
            return groups
        raise ValueError(f"class_groups must be {shape}, got {groups!r}")
    if not isinstance(groups, (Sequence, set, frozenset)) or isinstance(groups, bytes):
        raise ValueError(f"class_groups must be {shape}, got {groups!r}")  # noqa: TRY004
    out: list[tuple[str | int, ...]] = []
    group_of: dict[str | int, int] = {}
    for i, group in enumerate(groups):
        if isinstance(group, (str, int, np.integer)):
            raise ValueError(  # noqa: TRY004
                f"class_groups must be {shape}, but holds {group!r} directly. "
                "For one group, wrap your list in another list."
            )
        if not isinstance(group, (Sequence, set, frozenset)) or isinstance(group, bytes):
            raise ValueError(f"Each class group must be a list, got {group!r}")  # noqa: TRY004
        if not group:
            raise ValueError("class_groups holds an empty group")
        for item in group:
            if isinstance(item, bool) or not isinstance(item, (str, int, np.integer)):
                raise ValueError(f"A class must be a name or an integer id, got {item!r}")  # noqa: TRY004
            if group_of.setdefault(item, i) != i:
                raise ValueError(f"Class {item!r} is in two class groups")
        out.append(tuple(group))
    return tuple(out) or None


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {value!r}")  # noqa: TRY004
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


class Tracker:
    """Follow objects across the frames of one video or camera.

    Boxes are in pixels. Objects of different classes are never matched, unless
    ``class_groups`` puts their classes together.

    A strong box (score ``>= conf``) continues a track or, from
    ``new_track_conf`` up, starts one. A weak box (``low_conf < score < conf``)
    can only continue a track that was seen in the previous update, so pass the
    detector's low-score boxes too.

    On the first update, new objects are confirmed and returned at once. After
    that a new object is returned from its second consecutive sighting.

    Args:
        kind: ``"bytetrack"`` (plain overlap), ``"cbiou"`` (boxes enlarged by
            0.3, then 0.5, for fast objects and low frame rates) or
            ``"botsort"`` (bytetrack plus camera-motion correction, no ReID).
        conf: Lowest score of a strong box.
        low_conf: Weak boxes score above this.
        new_track_conf: Lowest score that starts a track. Defaults to
            ``min(conf + 0.1, 1.0)``.
        lost_seconds: A track unseen for longer than this is dropped.
        fps: Frame rate assumed when :meth:`update` gets no timestamp.
        class_groups: Classes that can continue each other's tracks, for a detector
            that flickers between look-alikes: a list of groups of class names or
            ids, such as ``[["car", "truck", "bus"], ["horse", "cow"]]``, or
            ``"all"``. A class in no group matches only itself. Each returned box
            keeps the class the detector gave it in that frame, so one track id
            can carry different labels over time. Names are looked up in the
            ``class_names`` of the detections; an unknown one raises ``ValueError``.
    """

    def __init__(
        self,
        kind: str = "bytetrack",
        *,
        conf: float = 0.4,
        low_conf: float = 0.1,
        new_track_conf: float | None = None,
        lost_seconds: float = 1.0,
        fps: float = 30.0,
        class_groups: Sequence[Sequence[str | int]] | str | None = None,
    ):
        if not isinstance(kind, str) or kind not in _BUFFERS:
            names = ", ".join(repr(k) for k in _BUFFERS)
            raise ValueError(f"Unknown tracker kind {kind!r}. Valid names: {names}")
        conf = _number("conf", conf)
        low_conf = _number("low_conf", low_conf)
        if new_track_conf is None:
            new_track_conf = min(conf + 0.1, 1.0)
        new_track_conf = _number("new_track_conf", new_track_conf)
        if not 0.0 <= low_conf <= conf <= new_track_conf <= 1.0:
            raise ValueError(
                "Expected 0 <= low_conf <= conf <= new_track_conf <= 1, got "
                f"low_conf={low_conf}, conf={conf}, new_track_conf={new_track_conf}"
            )
        lost_seconds = _number("lost_seconds", lost_seconds)
        if lost_seconds <= 0:
            raise ValueError(f"lost_seconds must be > 0, got {lost_seconds}")
        fps = _number("fps", fps)
        if fps <= 0:
            raise ValueError(f"fps must be > 0, got {fps}")

        self.class_groups = _check_groups(class_groups)
        # Sorted class ids in a group, and the engine class id of each.
        self._lookup: tuple[np.ndarray, np.ndarray] | None = None
        self._lookup_names: list[str] | None = None
        self._warned_names = False

        self.kind = kind
        self.conf = conf
        self.low_conf = low_conf
        self.new_track_conf = new_track_conf
        self.lost_seconds = lost_seconds
        self.fps = fps
        self._camera = CameraMotion() if kind == "botsort" else None
        self._warned_gap = False
        self.reset()

    def reset(self) -> None:
        """Forget every track and restart ids at 1, for a new video."""
        # Scores are float32, so round the thresholds the same way: a score equal
        # to a threshold must count as reaching it.
        self._engine = Engine(
            high=float(np.float32(self.conf)),
            low=float(np.float32(self.low_conf)),
            new=float(np.float32(self.new_track_conf)),
            max_age=self.lost_seconds * _FRAME_RATE,
            buffers=_BUFFERS[self.kind],
        )
        if self._camera is not None:
            self._camera = CameraMotion()
        self._started = False
        self._timestamp: float | None = None

    def _elapsed(self, timestamp: float | None) -> float:
        """Seconds since the previous update, after checking ``timestamp``."""
        if self._started and (timestamp is None) != (self._timestamp is None):
            raise ValueError(
                "Pass a timestamp to every update() or to none; call reset() to switch."
            )
        if timestamp is None or not self._started:
            return 1.0 / self.fps
        if timestamp <= self._timestamp:
            raise ValueError(
                f"timestamp must increase: got {timestamp} after {self._timestamp}"
            )
        return timestamp - self._timestamp

    def _group_lookup(self, class_names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Resolve ``class_groups`` against ``class_names``, once per list of names."""
        names = list(class_names)
        # Without names, keep what an earlier list of names resolved to.
        if self._lookup is not None and (not names or names == self._lookup_names):
            return self._lookup
        group_of: dict[int, int] = {}
        unresolved = False
        for i, group in enumerate(self.class_groups):
            if not names:
                unresolved |= any(isinstance(item, str) for item in group)
                group = [item for item in group if not isinstance(item, str)]
            for class_id in _resolve_class_set(group, names):
                if group_of.setdefault(class_id, i) != i:
                    raise ValueError(
                        f"Class id {class_id} ({names[class_id]!r}) is in two class groups"
                    )
        keys = np.array(sorted(group_of), np.int64)
        values = np.array([_GROUP_ID + group_of[k] for k in keys.tolist()], np.int64)
        if not unresolved:  # otherwise try again when there are names
            self._lookup, self._lookup_names = (keys, values), names
        return keys, values

    def _engine_classes(self, detections: Detections) -> np.ndarray:
        """Class ids as the engine matches them: one id for each class group."""
        class_ids = detections.class_ids
        if self.class_groups is None:
            return class_ids
        if self.class_groups == "all":
            return np.zeros(len(class_ids), np.int64)
        keys, values = self._group_lookup(detections.class_names)
        if (
            self._lookup is None
            and len(class_ids)
            and not detections.class_names
            and not self._warned_names
        ):
            self._warned_names = True
            warnings.warn(
                "class_groups names classes, but the detections have no class_names, "
                "so those names are not grouped. Use class ids instead.",
                UserWarning,
                stacklevel=3,
            )
        if not len(keys):
            return class_ids
        at = np.minimum(np.searchsorted(keys, class_ids), len(keys) - 1)
        return np.where(keys[at] == class_ids, values[at], class_ids)

    def update(
        self,
        detections: Detections,
        *,
        timestamp: float | None = None,
        image: np.ndarray | None = None,
    ) -> Detections:
        """Add one frame and return the detections that belong to a confirmed track.

        Args:
            detections: This frame's detections. Not modified. Boxes with
                non-finite values or no area are ignored.
            timestamp: Time of the frame in seconds, increasing. Give it on every
                update or on none; without it frames are ``1 / fps`` apart.
            image: The frame, needed by ``"botsort"`` and ignored otherwise.

        Returns:
            The tracked detections in their input order, with their original
            boxes and classes and ``track_ids`` (int64) set. A new object is missing until
            its second consecutive sighting, except on the first update.
        """
        if timestamp is not None:
            timestamp = _number("timestamp", timestamp)
        elapsed = self._elapsed(timestamp)
        classes = self._engine_classes(detections)  # raises before any state changes
        if self._camera is not None:
            if image is None:
                raise ValueError("kind='botsort' needs the frame: update(..., image=frame)")
            image = check_image(image)

        if self._started and not self._warned_gap and self._engine.expires(elapsed * _FRAME_RATE):
            self._warned_gap = True
            warnings.warn(
                f"{elapsed:.3g} s between updates is longer than lost_seconds="
                f"{self.lost_seconds:g}, so every track is lost at this frame rate. "
                "Raise lost_seconds.",
                UserWarning,
                stacklevel=2,
            )

        boxes = detections.xyxy
        scores = detections.scores
        valid = (
            np.isfinite(boxes).all(1)
            & np.isfinite(scores)
            & (boxes[:, 2] > boxes[:, 0])
            & (boxes[:, 3] > boxes[:, 1])
        )
        index = np.nonzero(valid)[0]
        warp = self._camera(image) if self._camera is not None else None
        ids = self._engine.update(
            boxes[index],
            scores[index],
            classes[index],
            dt=elapsed * _FRAME_RATE,
            warp=warp,
        )
        self._started = True
        self._timestamp = timestamp

        tracked = ids > 0
        out = detections[index[tracked]]
        out.track_ids = ids[tracked]
        return out
