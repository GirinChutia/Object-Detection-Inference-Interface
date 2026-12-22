"""Public tracker: turns per-frame detections into detections with stable ids."""

from __future__ import annotations

import math
import warnings

import numpy as np

from odii.detections import Detections
from odii.tracking._camera import CameraMotion, check_image
from odii.tracking._engine import Engine

_FRAME_RATE = 30.0  # the engine counts time in frames of 1/30 s

_BUFFERS = {
    "bytetrack": (0.0,),
    "cbiou": (0.3, 0.5),
    "botsort": (0.0,),
}


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {value!r}")  # noqa: TRY004
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


class Tracker:
    """Follow objects across the frames of one video or camera.

    Boxes are in pixels. Objects of different classes are never matched.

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
            boxes and ``track_ids`` (int64) set. A new object is missing until
            its second consecutive sighting, except on the first update.
        """
        if timestamp is not None:
            timestamp = _number("timestamp", timestamp)
        elapsed = self._elapsed(timestamp)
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
            detections.class_ids[index],
            dt=elapsed * _FRAME_RATE,
            warp=warp,
        )
        self._started = True
        self._timestamp = timestamp

        tracked = ids > 0
        out = detections[index[tracked]]
        out.track_ids = ids[tracked]
        return out
