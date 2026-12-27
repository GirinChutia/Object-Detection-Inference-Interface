"""Fast, torch-free upstream input quality gates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class QualityResult:
    """Result of evaluating a single image with :class:`InputQualityGate`."""

    passed: bool
    blur_score: float
    dark_ratio: float
    bright_ratio: float
    std_dev: float
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "blur_score": self.blur_score,
            "dark_ratio": self.dark_ratio,
            "bright_ratio": self.bright_ratio,
            "std_dev": self.std_dev,
            "reasons": list(self.reasons),
        }


def _normalize_to_uint8(image: np.ndarray) -> np.ndarray:
    """Convert an image array to uint8 in [0, 255]."""
    if image.dtype == np.uint8:
        return image
    if image.dtype == np.uint16:
        if image.size == 0:
            return np.empty(image.shape, dtype=np.uint8)
        hi = int(image.max())
        if hi <= 255:
            return image.astype(np.uint8)
        if hi <= 4095:
            return (image >> 4).astype(np.uint8)
        return (image >> 8).astype(np.uint8)
    if image.dtype == np.int16:
        if image.size == 0:
            return np.empty(image.shape, dtype=np.uint8)
        arr = image.astype(np.float32)
        lo = float(arr.min())
        hi = float(arr.max())
        if lo >= 0.0 and hi <= 255.0:
            return arr.astype(np.uint8)
        if hi == lo:
            return np.full(image.shape, int(np.clip(lo, 0.0, 255.0)), dtype=np.uint8)
        return np.clip((arr - lo) * (255.0 / (hi - lo)), 0.0, 255.0).astype(np.uint8)
    if np.issubdtype(image.dtype, np.floating):
        arr = np.nan_to_num(
            image.astype(np.float32, copy=False), nan=0.0, posinf=255.0, neginf=0.0
        )
        if arr.size > 0:
            lo = float(arr.min())
            hi = float(arr.max())
            if lo >= 0.0 and hi <= 1.0:
                arr = arr * 255.0
        return np.clip(arr, 0.0, 255.0).astype(np.uint8)
    return np.clip(image, 0, 255).astype(np.uint8)


def _prepare_gray_uint8(image: np.ndarray, max_dim: int) -> np.ndarray:
    """Validate, normalize dtype, downsample to ``max_dim``, and convert to grayscale."""
    if image.ndim == 2:
        channels = 1
    elif image.ndim == 3 and image.shape[2] in (1, 3, 4):
        channels = image.shape[2]
    else:
        raise ValueError(
            f"Expected 2D or HxWx{{1,3,4}} image array, got shape {image.shape}"
        )

    arr = _normalize_to_uint8(image)
    h, w = arr.shape[:2]
    if max_dim > 0 and max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))
        arr = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    if arr.ndim == 2:
        return arr
    if channels == 1:
        return arr[:, :, 0]
    if channels == 3:
        return cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)


class InputQualityGate:
    """Check blur, exposure, and contrast/dead-frame metrics on input images."""

    def __init__(
        self,
        min_blur: float | None = None,
        max_dark_ratio: float | None = None,
        max_bright_ratio: float | None = None,
        min_std: float | None = None,
        action: str = "flag",
        max_dim: int = 320,
        dark_threshold: int = 15,
        bright_threshold: int = 240,
    ) -> None:
        if action not in ("flag", "reject"):
            raise ValueError(f"action must be 'flag' or 'reject', got {action!r}")

        self.min_blur = min_blur
        self.max_dark_ratio = max_dark_ratio
        self.max_bright_ratio = max_bright_ratio
        self.min_std = min_std
        self.action = action
        self.max_dim = int(max_dim)
        self.dark_threshold = int(dark_threshold)
        self.bright_threshold = int(bright_threshold)

    def __call__(self, image: np.ndarray) -> QualityResult:
        gray = _prepare_gray_uint8(image, self.max_dim)

        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        dark_ratio = float(np.mean(gray <= self.dark_threshold))
        bright_ratio = float(np.mean(gray >= self.bright_threshold))
        std_dev = float(gray.std())

        reasons: list[str] = []
        if self.min_blur is not None and blur_score < self.min_blur:
            reasons.append("blur")
        if self.max_dark_ratio is not None and dark_ratio > self.max_dark_ratio:
            reasons.append("dark")
        if self.max_bright_ratio is not None and bright_ratio > self.max_bright_ratio:
            reasons.append("bright")
        if self.min_std is not None and std_dev < self.min_std:
            reasons.append("low_std")

        return QualityResult(
            passed=len(reasons) == 0,
            blur_score=blur_score,
            dark_ratio=dark_ratio,
            bright_ratio=bright_ratio,
            std_dev=std_dev,
            reasons=reasons,
        )

    def to_config(self) -> dict[str, Any]:
        return {
            "type": "InputQualityGate",
            "min_blur": self.min_blur,
            "max_dark_ratio": self.max_dark_ratio,
            "max_bright_ratio": self.max_bright_ratio,
            "min_std": self.min_std,
            "action": self.action,
            "max_dim": self.max_dim,
            "dark_threshold": self.dark_threshold,
            "bright_threshold": self.bright_threshold,
        }
