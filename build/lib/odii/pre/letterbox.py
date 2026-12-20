from __future__ import annotations

import cv2
import numpy as np

from ..stages import PreprocessMeta, Preprocessor


class Letterbox(Preprocessor):
    """Aspect-preserving resize + centred pad. BGR -> RGB float 0-1 NCHW tensor."""

    output_format = "rgb_float01_nchw"

    def __init__(self, size: int = 640, stride: int = 32, pad_value: int = 114):
        self.size, self.stride, self.pad_value = size, stride, pad_value

    def __call__(self, image: np.ndarray, device):
        import torch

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
        return torch.from_numpy(rgb)[None].to(device), meta
