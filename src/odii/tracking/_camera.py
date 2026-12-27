"""Camera motion between consecutive frames, from optical flow on a small grey copy."""

from __future__ import annotations

import numpy as np

_WIDTH = 320
_MAX_CORNERS = 200
_MIN_POINTS = 8
_MIN_INLIERS = 0.3
_MIN_SCALE = 0.5
_MAX_SCALE = 2.0


def check_image(image: np.ndarray) -> np.ndarray:
    """Return ``image`` as an array, or raise ``ValueError`` if it cannot be used."""
    image = np.asarray(image)
    if not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] in (1, 3, 4))):
        raise ValueError(f"image must be HxW or HxWx1/3/4, got shape {image.shape}")
    if image.size == 0:
        raise ValueError(f"image is empty, got shape {image.shape}")
    if not (image.dtype in (np.uint8, np.uint16) or image.dtype.kind == "f"):
        raise ValueError(f"image must be uint8, uint16 or float, got {image.dtype}")
    return image


def _small_gray(image: np.ndarray, scale: float) -> np.ndarray:
    """Downscaled ``uint8`` grey copy of a checked image."""
    import cv2

    if image.ndim == 3 and image.shape[2] == 1:
        image = image[..., 0]
    if image.dtype.kind == "f":
        image = image.astype(np.float32, copy=False)
    h, w = image.shape[:2]
    small = cv2.resize(
        np.ascontiguousarray(image),
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_LINEAR if scale >= 0.5 else cv2.INTER_AREA,
    )
    if small.dtype != np.uint8:
        small = np.nan_to_num(small.astype(np.float32), posinf=0.0, neginf=0.0)
        peak = float(small.max())
        # Snap to a usual value range so the brightness scale is stable between frames.
        full = next((v for v in (1.0, 255.0, 1023.0, 4095.0, 65535.0) if peak <= v), peak)
        small = np.clip(small * (255.0 / full), 0, 255).astype(np.uint8)
    if small.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if small.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        small = cv2.cvtColor(small, code)
    return small


class CameraMotion:
    """Estimates how the previous frame maps onto the current one."""

    def __init__(self):
        self._previous: np.ndarray | None = None
        self._size: tuple[int, int] | None = None

    def __call__(self, image: np.ndarray) -> np.ndarray | None:
        """Return a ``(2, 3)`` affine in full-image pixels, or ``None`` for no estimate.

        ``image`` must have passed :func:`check_image`.
        """
        import cv2

        size = image.shape[:2]
        scale = min(1.0, _WIDTH / size[1])
        gray = _small_gray(image, scale)
        previous, previous_size = self._previous, self._size
        self._previous, self._size = gray, size
        if previous is None or previous_size != size:
            return None
        try:
            corners = cv2.goodFeaturesToTrack(previous, _MAX_CORNERS, 0.01, 5)
            if corners is None or len(corners) < _MIN_POINTS:
                return None
            moved, status, _ = cv2.calcOpticalFlowPyrLK(
                previous, gray, corners, None, winSize=(15, 15), maxLevel=3
            )
            found = status[:, 0] == 1
            if found.sum() < _MIN_POINTS:
                return None
            warp, inliers = cv2.estimateAffinePartial2D(
                corners[found], moved[found], method=cv2.RANSAC, ransacReprojThreshold=1.5
            )
        except cv2.error:
            return None
        if warp is None or inliers.mean() < _MIN_INLIERS or not np.isfinite(warp).all():
            return None
        det = float(np.linalg.det(warp[:, :2]))
        warp_scale = float(np.sqrt(abs(det))) if np.isfinite(det) else 0.0
        if not (_MIN_SCALE <= warp_scale <= _MAX_SCALE):
            return None
        warp[:, 2] /= scale
        return warp
