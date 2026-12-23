"""YOLOv4 from Darknet files: the image is stretched to the cfg's input size."""

from __future__ import annotations

import cv2
import numpy as np

from ..pre.letterbox import fit_to_stride
from ..stages import PreprocessMeta, Preprocessor
from ._darknet import build_darknet

WEIGHTS_URL = "https://github.com/AlexeyAB/darknet#pre-trained-models"


class StretchResize(Preprocessor):
    """cv2.resize to (width, height), BGR -> RGB, /255, NCHW float. Boxes come back normalised."""

    output_format = "rgb_float01_nchw"
    fixed_size = True
    stride = 32

    def __init__(self, width: int, height: int):
        self.size = (height, width)

    @property
    def size(self) -> tuple[int, int]:
        """(height, width); setting it rounds each side up to a multiple of 32."""
        return (self.height, self.width)

    @size.setter
    def size(self, value: int | tuple[int, int]) -> None:
        h, w = value if isinstance(value, (tuple, list)) else (value, value)
        self.height, self.width = fit_to_stride(h, self.stride), fit_to_stride(w, self.stride)

    def _fill_one(self, image: np.ndarray, dst: np.ndarray) -> PreprocessMeta:
        h, w = image.shape[:2]
        resized = (
            cv2.resize(image, (self.width, self.height))
            if (w, h) != (self.width, self.height)
            else image
        )
        dst[:] = resized[:, :, ::-1].transpose(2, 0, 1)
        return PreprocessMeta(
            (h, w), (self.height, self.width), (self.width / w, self.height / h)
        )

    def __call__(self, image: np.ndarray, device=None) -> tuple[np.ndarray, PreprocessMeta]:
        out = np.empty((1, 3, self.height, self.width), dtype=np.float32)
        meta = self._fill_one(image, out[0])
        out /= 255.0
        return out, meta

    def pre_batch(self, images, device=None) -> tuple[np.ndarray, list[PreprocessMeta]]:
        imgs = list(images)
        if not imgs:
            return np.empty((0, 3, self.height, self.width), dtype=np.float32), []
        batch = np.empty((len(imgs), 3, self.height, self.width), dtype=np.float32)
        metas: list[PreprocessMeta] = []
        for i, image in enumerate(imgs):
            metas.append(self._fill_one(image, batch[i]))
        batch /= 255.0
        return batch, metas


def build(variant: str = "", *, weights=None, device="auto", class_names=None, config=None,
          size: int | None = None, dtype: str = "fp32", **_):
    return build_darknet(
        "yolov4", lambda width, height: StretchResize(size or width, size or height),
        weights=weights, weights_url=WEIGHTS_URL, config=config,
        class_names=class_names, device=device, dtype=dtype,
    )
