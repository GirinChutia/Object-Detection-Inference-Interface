"""Composable preprocessing hooks executed before model letterboxing."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np


class PreHook:
    """Base class for composable image preprocessing hooks."""

    def __call__(self, image: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def to_config(self) -> dict[str, Any]:
        raise NotImplementedError


class ROICrop(PreHook):
    """Zero-copy ROI crop clamped to image bounds."""

    def __init__(self, xyxy: tuple[int, int, int, int]):
        if len(xyxy) != 4:
            raise ValueError(f"Expected 4 coordinates (x0, y0, x1, y1), got {xyxy!r}")
        self.xyxy = tuple(int(v) for v in xyxy)

    def crop_with_offset(self, image: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
        h, w = image.shape[:2]
        x0 = max(0, min(w, self.xyxy[0]))
        y0 = max(0, min(h, self.xyxy[1]))
        x1 = max(0, min(w, self.xyxy[2]))
        y1 = max(0, min(h, self.xyxy[3]))
        if x1 <= x0 or y1 <= y0:
            raise ValueError(
                f"Clamped ROI {(x0, y0, x1, y1)} has zero width or height for image size ({w}, {h})"
            )
        return image[y0:y1, x0:x1], (float(x0), float(y0))

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return self.crop_with_offset(image)[0]

    def to_config(self) -> dict[str, Any]:
        return {"type": "ROICrop", "xyxy": list(self.xyxy)}


class Windowing(PreHook):
    """Convert high-bit-depth or float images to 3-channel uint8 BGR."""

    def __init__(
        self,
        mode: str = "percentile",
        low: float = 1.0,
        high: float = 99.0,
        level: float | None = None,
        width: float | None = None,
    ):
        if mode == "percentile":
            if not (0.0 <= low < high <= 100.0):
                raise ValueError(
                    f"percentile mode requires 0 <= low < high <= 100, got low={low}, high={high}"
                )
        elif mode == "level_width":
            if level is None or width is None or width <= 0:
                raise ValueError(
                    "level_width mode requires level and positive width"
                )
        else:
            raise ValueError(f"Unsupported Windowing mode: {mode!r}")

        self.mode = mode
        self.low = float(low)
        self.high = float(high)
        self.level = None if level is None else float(level)
        self.width = None if width is None else float(width)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            data = image.astype(np.float32, copy=False)
            single_channel = True
        elif image.ndim == 3 and image.shape[2] == 1:
            data = image[:, :, 0].astype(np.float32, copy=False)
            single_channel = True
        elif image.ndim == 3 and image.shape[2] == 3:
            data = image.astype(np.float32, copy=False)
            single_channel = False
        elif image.ndim == 3 and image.shape[2] == 4:
            data = image[:, :, :3].astype(np.float32, copy=False)
            single_channel = False
        else:
            raise ValueError(
                f"Expected 2D or HxWx{{1,3,4}} array, got shape {image.shape}"
            )

        h, w = image.shape[:2]
        # integer inputs can't hold NaN/inf, so they skip the scan
        finite = None if image.dtype.kind in "uib" else np.isfinite(data)
        if finite is not None and finite.all():
            finite = None
        if self.mode == "percentile":
            values = data if finite is None else data[finite]
            if values.size == 0:
                return np.zeros((h, w, 3), dtype=np.uint8)
            lo, hi = np.percentile(values, [self.low, self.high])
        else:
            assert self.level is not None and self.width is not None
            lo = self.level - self.width / 2.0
            hi = self.level + self.width / 2.0

        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            return np.zeros((h, w, 3), dtype=np.uint8)

        if finite is not None:
            data = np.nan_to_num(data, nan=lo, neginf=lo, posinf=hi)
        scaled = np.clip((data - lo) / (hi - lo), 0.0, 1.0) * 255.0
        out = np.rint(scaled).astype(np.uint8)
        if single_channel:
            return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
        return np.ascontiguousarray(out)

    def to_config(self) -> dict[str, Any]:
        return {
            "type": "Windowing",
            "mode": self.mode,
            "low": self.low,
            "high": self.high,
            "level": self.level,
            "width": self.width,
        }


class CLAHE(PreHook):
    """Contrast Limited Adaptive Histogram Equalization returning 3-channel uint8 BGR."""

    def __init__(self, clip_limit: float = 2.0, tile_grid_size: tuple[int, int] = (8, 8)):
        self.clip_limit = float(clip_limit)
        self.tile_grid_size = (int(tile_grid_size[0]), int(tile_grid_size[1]))
        self._local = threading.local()
        self._get_clahe()

    @property
    def _clahe(self) -> cv2.CLAHE | None:
        return getattr(self._local, "clahe", None)

    def _get_clahe(self) -> cv2.CLAHE:
        params = (self.clip_limit, self.tile_grid_size)
        clahe = getattr(self._local, "clahe", None)
        if clahe is None or getattr(self._local, "params", None) != params:
            clahe = cv2.createCLAHE(
                clipLimit=self.clip_limit,
                tileGridSize=self.tile_grid_size,
            )
            self._local.clahe = clahe
            self._local.params = params
        return clahe

    def __getstate__(self) -> dict[str, Any]:
        return {
            "clip_limit": self.clip_limit,
            "tile_grid_size": self.tile_grid_size,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.clip_limit = state["clip_limit"]
        self.tile_grid_size = state["tile_grid_size"]
        self._local = threading.local()

    def __call__(self, image: np.ndarray) -> np.ndarray:
        clahe = self._get_clahe()
        if image.ndim == 2:
            enhanced = clahe.apply(image)
            if enhanced.dtype != np.uint8:
                enhanced = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        if image.ndim == 3 and image.shape[2] == 1:
            enhanced = clahe.apply(image[:, :, 0])
            if enhanced.dtype != np.uint8:
                enhanced = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        if image.ndim == 3 and image.shape[2] == 3:
            bgr = image
            if bgr.dtype != np.uint8:
                bgr = cv2.normalize(bgr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            l_eq = clahe.apply(l_chan)
            merged = cv2.merge((l_eq, a_chan, b_chan))
            return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        raise ValueError(f"Expected 2D, HxWx1, or HxWx3 array, got shape {image.shape}")

    def to_config(self) -> dict[str, Any]:
        return {
            "type": "CLAHE",
            "clip_limit": self.clip_limit,
            "tile_grid_size": list(self.tile_grid_size),
        }


class ComposePre(PreHook):
    """Run a sequence of PreHooks, ordering ROICrop hooks first."""

    def __init__(self, hooks: Sequence[PreHook]):
        roi_hooks = [h for h in hooks if isinstance(h, ROICrop)]
        other_hooks = [h for h in hooks if not isinstance(h, ROICrop)]
        self.hooks: tuple[PreHook, ...] = tuple(roi_hooks + other_hooks)

    def apply(self, image: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
        img = image
        ox, oy = 0.0, 0.0
        for hook in self.hooks:
            if isinstance(hook, ROICrop):
                img, (dx, dy) = hook.crop_with_offset(img)
                ox += dx
                oy += dy
            else:
                img = hook(img)
        return img, (ox, oy)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return self.apply(image)[0]

    def to_config(self) -> dict[str, Any]:
        return {
            "type": "ComposePre",
            "hooks": [h.to_config() for h in self.hooks],
        }
