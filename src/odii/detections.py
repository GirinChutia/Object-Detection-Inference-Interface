"""Model-agnostic detection results. numpy only: importing this never imports torch."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Detections:
    xyxy: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    scores: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))
    class_ids: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.int64))
    class_names: list[str] = field(default_factory=list)
    disagreement: np.ndarray | None = None
    near_misses: Detections | None = None
    meta: dict[str, Any] = field(default_factory=dict)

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
        if self.meta:
            out["meta"] = dict(self.meta)
        return out

    def plot(self, image: np.ndarray) -> np.ndarray:
        """Return a copy of a BGR image with boxes and labels drawn."""
        import cv2

        out = np.ascontiguousarray(image).copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        for box, score, cid in zip(self.xyxy, self.scores, self.class_ids):
            x1, y1, x2, y2 = (max(0, int(v)) for v in box)
            label = f"{self._name(int(cid))}: {float(score):.2f}"
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 2)
            (tw, th), _ = cv2.getTextSize(label, font, 0.6, 1)
            base = y1 - 10 if y1 - 10 - th >= 0 else y1 + th + 10  # keep the label on-image
            cv2.rectangle(out, (x1, base - th - 2), (x1 + tw, base + 3), (255, 255, 255), -1)
            cv2.putText(out, label, (x1, base), font, 0.6, (0, 0, 255), 1)
        return out

    def save(self, image: np.ndarray, path: str) -> None:
        import cv2

        if not cv2.imwrite(str(path), self.plot(image)):
            raise ValueError(f"Could not write image to {path!r}")

    def to_supervision(self):
        try:
            import supervision as sv
        except ImportError as e:
            raise ImportError("to_supervision() needs `pip install odii[supervision]`") from e
        return sv.Detections(xyxy=self.xyxy, confidence=self.scores, class_id=self.class_ids)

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
