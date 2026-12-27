"""Model-agnostic detection results. numpy only: importing this never imports torch."""

from __future__ import annotations

import colorsys
import csv
import io
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _track_color(track_id: int) -> tuple[int, int, int]:
    """Stable BGR colour per track ID; golden-ratio hue steps keep neighbouring IDs apart."""
    hue = (track_id * 0.6180339887498949) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.9)
    return int(b * 255), int(g * 255), int(r * 255)


@dataclass
class Detections:
    xyxy: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    scores: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))
    class_ids: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.int64))
    class_names: list[str] = field(default_factory=list)
    disagreement: np.ndarray | None = None
    near_misses: Detections | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    track_ids: np.ndarray | None = None  # one int64 per box, set by a tracker

    def __post_init__(self):
        self.xyxy = np.asarray(self.xyxy, dtype=np.float32).reshape(-1, 4)
        self.scores = np.asarray(self.scores, dtype=np.float32).reshape(-1)
        self.class_ids = np.asarray(self.class_ids).astype(np.int64).reshape(-1)
        n = len(self.xyxy)
        if len(self.scores) != n or len(self.class_ids) != n:
            raise ValueError(
                f"xyxy ({n}), scores ({len(self.scores)}) and class_ids "
                f"({len(self.class_ids)}) must have the same length"
            )
        if self.disagreement is not None:
            self.disagreement = np.asarray(self.disagreement, dtype=np.float32).reshape(-1)
            if len(self.disagreement) != n:
                raise ValueError(
                    f"disagreement ({len(self.disagreement)}) must match xyxy ({n}) length"
                )
        if self.track_ids is not None:
            self.track_ids = np.asarray(self.track_ids).astype(np.int64).reshape(-1)
            if len(self.track_ids) != n:
                raise ValueError(f"track_ids ({len(self.track_ids)}) must match xyxy ({n}) length")
        if self.meta is None:
            self.meta = {}

    @classmethod
    def empty(cls, names: list[str] | None = None) -> Detections:
        return cls(class_names=list(names or []))

    def __len__(self) -> int:
        return len(self.xyxy)

    def __getitem__(self, idx) -> Detections:
        """Boolean-mask, index-array or slice selection. A single int keeps 1 row."""
        if isinstance(idx, (int, np.integer)):
            idx = [idx]
        dis = self.disagreement[idx] if self.disagreement is not None else None
        return Detections(
            self.xyxy[idx],
            self.scores[idx],
            self.class_ids[idx],
            self.class_names,
            disagreement=dis,
            meta=dict(self.meta),
            track_ids=self.track_ids[idx] if self.track_ids is not None else None,
        )

    def labels(self) -> list[str]:
        return [self._name(c) for c in self.class_ids]

    def _name(self, class_id: int) -> str:
        if 0 <= class_id < len(self.class_names):
            return self.class_names[class_id]
        return f"class_{class_id}"

    def to_dict(self) -> dict:
        out = {
            "boxes": self.xyxy.tolist(),
            "scores": self.scores.tolist(),
            "class_ids": self.class_ids.tolist(),
            "class_names": self.labels(),
        }
        if self.disagreement is not None:
            out["disagreement"] = self.disagreement.tolist()
        if self.track_ids is not None:
            out["track_ids"] = self.track_ids.tolist()
        if self.meta:
            out["meta"] = dict(self.meta)
        return out

    def plot(self, image: np.ndarray) -> np.ndarray:
        """Return a copy of a BGR image with boxes and labels drawn.

        With ``track_ids`` set, labels start with ``#<id>`` and each ID has its own colour.
        """
        import cv2

        out = np.ascontiguousarray(image).copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        for i, (box, score, cid) in enumerate(zip(self.xyxy, self.scores, self.class_ids)):
            x1, y1, x2, y2 = (max(0, int(v)) for v in box)
            label = f"{self._name(int(cid))}: {float(score):.2f}"
            color, fill, ink = (0, 0, 255), (255, 255, 255), (0, 0, 255)
            if self.track_ids is not None:
                tid = int(self.track_ids[i])
                label = f"#{tid} {label}"
                color = fill = _track_color(tid)
                b, g, r = color
                light = 0.299 * r + 0.587 * g + 0.114 * b > 128
                ink = (0, 0, 0) if light else (255, 255, 255)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, font, 0.6, 1)
            base = y1 - 10 if y1 - 10 - th >= 0 else y1 + th + 10  # keep the label on-image
            cv2.rectangle(out, (x1, base - th - 2), (x1 + tw, base + 3), fill, -1)
            cv2.putText(out, label, (x1, base), font, 0.6, ink, 1)
        return out

    def save(self, image: np.ndarray, path: str) -> None:
        import cv2

        if not cv2.imwrite(str(path), self.plot(image)):
            raise ValueError(f"Could not write image to {path!r}")

    def to_supervision(self):
        try:
            import supervision as sv
        except ImportError as e:
            raise ImportError("to_supervision() needs `pip install pyodii[supervision]`") from e
        return sv.Detections(
            xyxy=self.xyxy,
            confidence=self.scores,
            class_id=self.class_ids,
            tracker_id=self.track_ids,
        )

    def filter(
        self,
        *,
        min_score=None,
        classes=None,
        exclude_classes=None,
        min_area=None,
        max_area=None,
        zones=None,
        zone_mode: str = "center",
    ) -> Detections:
        """Apply composable post-detection filters and return a new ``Detections``."""
        from odii.post.filters import (
            ClassFilter,
            SizeFilter,
            ZoneFilter,
            apply_per_class_conf,
        )

        out = self
        if min_score is not None:
            out = apply_per_class_conf(out, min_score)
        if classes is not None or exclude_classes is not None:
            out = ClassFilter(classes=classes, exclude_classes=exclude_classes)(out)
        if min_area is not None or max_area is not None:
            out = SizeFilter(min_area=min_area, max_area=max_area)(out)
        if zones is not None:
            out = ZoneFilter(polygons=zones, mode=zone_mode)(out)
        return out

    def uncertain(
        self,
        low: float = 0.25,
        high: float = 0.60,
        max_disagreement: float | None = None,
    ) -> Detections:
        """Select detections in ``[low, high)`` confidence or above ``max_disagreement``."""
        if not (0.0 <= low <= high <= 1.0):
            raise ValueError(
                f"Expected 0.0 <= low <= high <= 1.0, got low={low!r}, high={high!r}"
            )
        if max_disagreement is not None and not (0.0 <= max_disagreement <= 1.0):
            raise ValueError(
                f"Expected 0.0 <= max_disagreement <= 1.0, got {max_disagreement!r}"
            )
        mask = (self.scores >= low) & (self.scores < high)
        if max_disagreement is not None and self.disagreement is not None:
            mask = mask | (self.disagreement > max_disagreement)
        return self[mask]

    def crops(
        self,
        image: np.ndarray,
        pad: float = 0,
        square: bool = False,
    ) -> list[np.ndarray]:
        """Return copies of cropped image regions for each detection box.

        Args:
            image: Source image array of shape ``(H, W, ...)``.
            pad: Padding around each box. A float strictly between ``0`` and ``1``
                is treated as fractional padding relative to box width/height
                (``pad_x = w * pad``, ``pad_y = h * pad``). An ``int`` or value
                ``>= 1`` is treated as pixel padding. Negative values and ``bool``
                raise ``ValueError``.
            square: If ``True``, expand the shorter side equally around the box
                center to match the longer side before clamping to image bounds.

        Returns:
            List of contiguous image copies. Degenerate boxes that clamp to zero
            width or height within ``image`` are skipped.
        """
        if (
            isinstance(pad, bool)
            or not isinstance(pad, (int, float, np.integer, np.floating))
            or not math.isfinite(float(pad))
            or float(pad) < 0.0
        ):
            raise ValueError(f"pad must be a finite non-negative int or float, got {pad!r}")

        height, width = image.shape[:2]
        pad_f = float(pad)
        is_fractional = isinstance(pad, (float, np.floating)) and 0.0 < pad_f < 1.0
        out: list[np.ndarray] = []

        for box in self.xyxy:
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            bw = x2 - x1
            bh = y2 - y1
            if bw <= 0.0 or bh <= 0.0:
                continue

            if is_fractional:
                pad_x = bw * pad_f
                pad_y = bh * pad_f
            else:
                pad_x = pad_f
                pad_y = pad_f

            x1 -= pad_x
            x2 += pad_x
            y1 -= pad_y
            y2 += pad_y

            if square:
                cw = x2 - x1
                ch = y2 - y1
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                side = max(cw, ch)
                half = side / 2.0
                x1, x2 = cx - half, cx + half
                y1, y2 = cy - half, cy + half

            ix1 = max(0, min(width, int(np.floor(x1))))
            iy1 = max(0, min(height, int(np.floor(y1))))
            ix2 = max(0, min(width, int(np.ceil(x2))))
            iy2 = max(0, min(height, int(np.ceil(y2))))

            if ix2 <= ix1 or iy2 <= iy1:
                continue

            out.append(image[iy1:iy2, ix1:ix2].copy())

        return out

    def to_yolo(
        self,
        image_shape: tuple[int, int],
        include_conf: bool = False,
    ) -> list[str]:
        """Format detections as normalized YOLO label lines.

        Args:
            image_shape: ``(height, width)`` (extra trailing channels ignored).
            include_conf: Append the detection confidence score when ``True``.
        """
        h, w = image_shape[:2]
        if h <= 0 or w <= 0:
            raise ValueError(f"image_shape height and width must be > 0, got {(h, w)!r}")

        lines: list[str] = []
        for box, score, cid in zip(self.xyxy, self.scores, self.class_ids):
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            cx = ((x1 + x2) / 2.0) / w
            cy = ((y1 + y2) / 2.0) / h
            line = f"{int(cid)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
            if include_conf:
                line += f" {float(score):.6f}"
            lines.append(line)
        return lines

    def to_coco(
        self,
        image_id: int = 1,
        start_ann_id: int = 1,
    ) -> list[dict[str, Any]]:
        """Format detections as COCO annotation dictionaries."""
        annotations: list[dict[str, Any]] = []
        for idx, (box, score, cid) in enumerate(zip(self.xyxy, self.scores, self.class_ids)):
            x1, y1, x2, y2 = (float(v) for v in box)
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            annotations.append(
                {
                    "id": start_ann_id + idx,
                    "image_id": image_id,
                    "category_id": int(cid),
                    "bbox": [x1, y1, bw, bh],
                    "area": bw * bh,
                    "score": float(score),
                    "iscrowd": 0,
                }
            )
            if self.track_ids is not None:
                annotations[-1]["track_id"] = int(self.track_ids[idx])
        return annotations

    def to_csv(self, include_header: bool = True) -> str:
        """Serialize detections to CSV text using ``csv.writer``."""
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        tracked = self.track_ids is not None
        if include_header:
            header = ["x1", "y1", "x2", "y2", "score", "class_id", "class_name"]
            writer.writerow(header + ["track_id"] if tracked else header)
        for i, (box, score, cid) in enumerate(zip(self.xyxy, self.scores, self.class_ids)):
            x1, y1, x2, y2 = (float(v) for v in box)
            c = int(cid)
            row = [x1, y1, x2, y2, float(score), c, self._name(c)]
            writer.writerow(row + [int(self.track_ids[i])] if tracked else row)
        return buf.getvalue()
