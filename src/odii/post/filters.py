"""Composable, numpy-only post-detection filters and per-class thresholds."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from odii.detections import Detections

_VALID_ZONE_MODES = ("center", "any", "all")


def _build_name_to_id(class_names: Sequence[str]) -> dict[str, int]:
    return {name: idx for idx, name in enumerate(class_names)}


def _resolve_class_set(
    classes: Sequence[str | int], class_names: Sequence[str]
) -> set[int]:
    name_to_id = _build_name_to_id(class_names)
    resolved: set[int] = set()
    for item in classes:
        if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
            resolved.add(int(item))
        elif isinstance(item, str):
            if item not in name_to_id:
                raise ValueError(
                    f"Unknown class {item!r}. Known classes: {list(class_names)}"
                )
            resolved.add(name_to_id[item])
        else:
            raise TypeError(f"Expected str or int class specifier, got {type(item).__name__}")
    return resolved


def resolve_per_class_conf(
    conf: float | dict[str | int, float],
    class_names: list[str],
    default: float = 0.5,
) -> tuple[float, dict[int, float] | None, float]:
    """Resolve scalar or per-class confidence thresholds.

    Returns ``(min_conf_for_nms, per_id_map_or_None, fallback_conf)``.
    """
    if isinstance(conf, (int, float, np.integer, np.floating)) and not isinstance(conf, bool):
        val = float(conf)
        return val, None, val

    if not isinstance(conf, dict):
        raise TypeError(f"conf must be a float or dict, got {type(conf).__name__}")

    fallback = float(conf["*"]) if "*" in conf else float(default)
    name_to_id = _build_name_to_id(class_names)
    per_id: dict[int, float] = {}

    for key, value in conf.items():
        if key == "*":
            continue
        if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            per_id[int(key)] = float(value)
        elif isinstance(key, str):
            if key not in name_to_id:
                raise ValueError(
                    f"Unknown class {key!r}. Known classes: {list(class_names)}"
                )
            per_id[name_to_id[key]] = float(value)
        else:
            raise TypeError(f"Expected str or int class key, got {type(key).__name__}")

    if per_id:
        covers_all = (
            "*" not in conf
            and bool(class_names)
            and all(i in per_id for i in range(len(class_names)))
        )
        min_conf = min(per_id.values()) if covers_all else min([*per_id.values(), fallback])
    else:
        min_conf = fallback

    return float(min_conf), (per_id or None), float(fallback)


def apply_per_class_conf(
    dets: Detections,
    conf: float | dict[str | int, float],
    default: float = 0.5,
) -> Detections:
    """Filter detections using a scalar or per-class confidence threshold map."""
    _, per_id, fallback = resolve_per_class_conf(conf, dets.class_names, default=default)
    if len(dets) == 0:
        return dets
    if per_id is None:
        return dets[dets.scores >= fallback]
    thresholds = np.array(
        [per_id.get(int(cid), fallback) for cid in dets.class_ids],
        dtype=np.float32,
    )
    return dets[dets.scores >= thresholds]


class ClassFilter:
    """Include and/or exclude detections by class name or class ID."""

    def __init__(
        self,
        classes: Sequence[str | int] | None = None,
        exclude_classes: Sequence[str | int] | None = None,
    ) -> None:
        self.classes = list(classes) if classes is not None else None
        self.exclude_classes = list(exclude_classes) if exclude_classes is not None else None

    def __call__(self, dets: Detections) -> Detections:
        include_ids = (
            _resolve_class_set(self.classes, dets.class_names)
            if self.classes is not None
            else None
        )
        exclude_ids = (
            _resolve_class_set(self.exclude_classes, dets.class_names)
            if self.exclude_classes is not None
            else None
        )
        if len(dets) == 0:
            return dets
        mask = np.ones(len(dets), dtype=bool)
        if include_ids is not None:
            mask &= np.isin(dets.class_ids, list(include_ids))
        if exclude_ids is not None:
            mask &= ~np.isin(dets.class_ids, list(exclude_ids))
        return dets[mask]

    def to_config(self) -> dict[str, Any]:
        return {
            "type": "ClassFilter",
            "classes": list(self.classes) if self.classes is not None else None,
            "exclude_classes": (
                list(self.exclude_classes) if self.exclude_classes is not None else None
            ),
        }


class SizeFilter:
    """Filter detections by box area, width, height, or aspect ratio (w / h)."""

    def __init__(
        self,
        min_area: float | None = None,
        max_area: float | None = None,
        min_width: float | None = None,
        max_width: float | None = None,
        min_height: float | None = None,
        max_height: float | None = None,
        min_aspect: float | None = None,
        max_aspect: float | None = None,
    ) -> None:
        self.min_area = min_area
        self.max_area = max_area
        self.min_width = min_width
        self.max_width = max_width
        self.min_height = min_height
        self.max_height = max_height
        self.min_aspect = min_aspect
        self.max_aspect = max_aspect

    def __call__(self, dets: Detections) -> Detections:
        if len(dets) == 0:
            return dets
        xyxy = dets.xyxy
        w = np.maximum(0.0, xyxy[:, 2] - xyxy[:, 0])
        h = np.maximum(0.0, xyxy[:, 3] - xyxy[:, 1])
        area = w * h
        mask = np.ones(len(dets), dtype=bool)

        if self.min_area is not None:
            mask &= area >= self.min_area
        if self.max_area is not None:
            mask &= area <= self.max_area
        if self.min_width is not None:
            mask &= w >= self.min_width
        if self.max_width is not None:
            mask &= w <= self.max_width
        if self.min_height is not None:
            mask &= h >= self.min_height
        if self.max_height is not None:
            mask &= h <= self.max_height
        if self.min_aspect is not None or self.max_aspect is not None:
            safe_h = np.where(h > 0.0, h, 1.0)
            aspect = np.where(h > 0.0, w / safe_h, 0.0)
            if self.min_aspect is not None:
                mask &= aspect >= self.min_aspect
            if self.max_aspect is not None:
                mask &= aspect <= self.max_aspect

        return dets[mask]

    def to_config(self) -> dict[str, Any]:
        return {
            "type": "SizeFilter",
            "min_area": self.min_area,
            "max_area": self.max_area,
            "min_width": self.min_width,
            "max_width": self.max_width,
            "min_height": self.min_height,
            "max_height": self.max_height,
            "min_aspect": self.min_aspect,
            "max_aspect": self.max_aspect,
        }


def _points_in_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon check for ``(N, 2)`` points."""
    if len(polygon) < 3:
        return np.zeros(len(points), dtype=bool)
    px = points[:, 0]
    py = points[:, 1]
    vx = polygon[:, 0]
    vy = polygon[:, 1]
    inside = np.zeros(len(points), dtype=bool)

    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = vx[i], vy[i]
        xj, yj = vx[j], vy[j]
        cond = (yi > py) != (yj > py)
        denom = yj - yi
        if denom != 0.0:
            x_intersect = (xj - xi) * (py - yi) / denom + xi
            inside ^= cond & (px < x_intersect)
        j = i
    return inside


class ZoneFilter:
    """Keep detections whose center or corners fall inside any ROI polygon."""

    def __init__(
        self,
        polygons: Sequence[np.ndarray | Sequence[tuple[float, float]]],
        mode: str = "center",
    ) -> None:
        if mode not in _VALID_ZONE_MODES:
            raise ValueError(
                f"Invalid ZoneFilter mode {mode!r}. Expected one of {_VALID_ZONE_MODES}."
            )
        self.polygons = [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in polygons]
        self.mode = mode

    def __call__(self, dets: Detections) -> Detections:
        n = len(dets)
        if n == 0:
            return dets
        if not self.polygons:
            return dets[np.zeros(n, dtype=bool)]

        xyxy = dets.xyxy.astype(np.float64, copy=False)
        x1, y1, x2, y2 = xyxy[:, 0], xyxy[:, 1], xyxy[:, 2], xyxy[:, 3]
        keep = np.zeros(n, dtype=bool)

        if self.mode == "center":
            centers = np.stack(((x1 + x2) * 0.5, (y1 + y2) * 0.5), axis=1)
            for poly in self.polygons:
                keep |= _points_in_polygon(centers, poly)
        else:
            corners = np.stack(
                [
                    np.stack((x1, y1), axis=1),
                    np.stack((x2, y1), axis=1),
                    np.stack((x2, y2), axis=1),
                    np.stack((x1, y2), axis=1),
                ],
                axis=1,
            ).reshape(n * 4, 2)
            for poly in self.polygons:
                inside = _points_in_polygon(corners, poly).reshape(n, 4)
                if self.mode == "any":
                    keep |= inside.any(axis=1)
                else:
                    keep |= inside.all(axis=1)

        return dets[keep]

    def to_config(self) -> dict[str, Any]:
        return {
            "type": "ZoneFilter",
            "polygons": [p.tolist() for p in self.polygons],
            "mode": self.mode,
        }


__all__ = [
    "ClassFilter",
    "SizeFilter",
    "ZoneFilter",
    "apply_per_class_conf",
    "resolve_per_class_conf",
]
