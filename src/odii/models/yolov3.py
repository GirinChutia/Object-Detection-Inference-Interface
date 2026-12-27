"""YOLOv3 from Darknet files: the image is letterboxed on grey, as Darknet does."""

from __future__ import annotations

from ..pre.letterbox import Letterbox
from ._darknet import build_darknet

WEIGHTS_URL = "https://pjreddie.com/media/files/yolov3.weights"


def build(variant: str = "", *, weights=None, device="auto", class_names=None, config=None,
          size: int | None = None, dtype: str = "fp32", **_):
    # a custom cfg states the size its model was trained at; the letterbox is square
    def pre_for(width, height):
        return Letterbox(size or (max(width, height) if config is not None else 416), pad_value=128)

    return build_darknet(
        "yolov3", pre_for, weights=weights,
        weights_url=WEIGHTS_URL, config=config, class_names=class_names, device=device,
        dtype=dtype,
    )
