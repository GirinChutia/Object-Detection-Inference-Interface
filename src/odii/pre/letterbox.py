from __future__ import annotations

import warnings

import cv2
import numpy as np

from ..stages import PreprocessMeta, Preprocessor


def fit_to_stride(size: int, stride: int) -> int:
    """``size`` rounded up to a multiple of ``stride``, with a warning if that changes it.

    Detection networks halve the image several times and fail on other sizes.
    """
    size = int(size)
    if size <= 0:
        raise ValueError(f"input size must be positive, got {size}")
    fitted = -(-size // stride) * stride
    if fitted != size:
        warnings.warn(
            f"input size {size} is not a multiple of {stride}; using {fitted}",
            UserWarning,
            stacklevel=3,
        )
    return fitted


class Letterbox(Preprocessor):
    """Scale to fit a square without distortion and fill the rest with ``pad_value``.

    BGR in, RGB float 0-1 NCHW out. ``size`` is rounded up to a multiple of
    ``stride``; ``stride=1`` keeps any size.
    """

    output_format = "rgb_float01_nchw"
    fixed_size = True

    def __init__(self, size: int = 640, stride: int = 32, pad_value: int = 114):
        self.stride, self.pad_value = stride, pad_value
        self.size = size

    @property
    def size(self) -> int:
        return self._size

    @size.setter
    def size(self, value: int) -> None:
        self._size = fit_to_stride(value, self.stride)

    def _fill_one(self, image: np.ndarray, canvas: np.ndarray) -> PreprocessMeta:
        """Write one image into ``canvas`` (3, size, size) and describe where it went."""
        height, width = image.shape[:2]
        scale = min(self.size / height, self.size / width)
        new_width, new_height = round(width * scale), round(height * scale)
        ratio = (scale, scale)
        if min(new_width, new_height) < 1:
            # a side that rounds to 0 px stays 1 px, and its boxes map back with the real ratio
            new_width, new_height = max(new_width, 1), max(new_height, 1)
            ratio = (new_width / width, new_height / height)
        if (new_width, new_height) != (width, height):
            image = cv2.resize(image, (new_width, new_height))
        # an odd leftover pixel goes to the bottom or right
        left, top = (self.size - new_width) // 2, (self.size - new_height) // 2
        canvas[:] = self.pad_value
        rgb = image[:, :, ::-1].transpose(2, 0, 1)
        canvas[:, top : top + new_height, left : left + new_width] = rgb
        canvas /= 255.0
        return PreprocessMeta(
            (height, width), (self.size, self.size), ratio, (float(left), float(top))
        )

    def __call__(self, image: np.ndarray, device=None) -> tuple[np.ndarray, PreprocessMeta]:
        batch, metas = self.pre_batch([image], device)
        return batch, metas[0]

    def pre_batch(self, images, device=None) -> tuple[np.ndarray, list[PreprocessMeta]]:
        images = list(images)
        batch = np.empty((len(images), 3, self.size, self.size), dtype=np.float32)
        return batch, [self._fill_one(image, batch[i]) for i, image in enumerate(images)]
