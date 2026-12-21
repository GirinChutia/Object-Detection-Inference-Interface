from __future__ import annotations

import cv2
import numpy as np

from ..stages import PreprocessMeta, Preprocessor


class Letterbox(Preprocessor):
    """Aspect-preserving resize + centred pad. BGR -> RGB float 0-1 NCHW array."""

    output_format = "rgb_float01_nchw"
    fixed_size = True

    def __init__(self, size: int = 640, stride: int = 32, pad_value: int = 114):
        self.size, self.stride, self.pad_value = size, stride, pad_value

    def _preprocess_one(self, image: np.ndarray) -> tuple[np.ndarray, PreprocessMeta]:
        h, w = image.shape[:2]
        r = min(self.size / h, self.size / w)
        nw, nh = round(w * r), round(h * r)
        dw, dh = (self.size - nw) / 2, (self.size - nh) / 2
        img = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else image
        top, bottom = round(dh - 0.1), round(dh + 0.1)
        left, right = round(dw - 0.1), round(dw + 0.1)
        img = cv2.copyMakeBorder(
            img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(self.pad_value,) * 3
        )
        rgb = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0
        meta = PreprocessMeta((h, w), img.shape[:2], (r, r), (float(left), float(top)))
        return rgb, meta

    def __call__(self, image: np.ndarray, device=None) -> tuple[np.ndarray, PreprocessMeta]:
        rgb, meta = self._preprocess_one(image)
        return rgb[None], meta

    def pre_batch(self, images, device=None) -> tuple[np.ndarray, list[PreprocessMeta]]:
        imgs = list(images)
        if not imgs:
            return np.empty((0, 3, self.size, self.size), dtype=np.float32), []
        batch = np.empty((len(imgs), 3, self.size, self.size), dtype=np.float32)
        metas: list[PreprocessMeta] = []
        for i, image in enumerate(imgs):
            rgb, meta = self._preprocess_one(image)
            batch[i] = rgb
            metas.append(meta)
        return batch, metas
