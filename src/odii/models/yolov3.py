"""YOLOv3 from Darknet files: the image is letterboxed on grey, as Darknet does."""

from __future__ import annotations

from ..pre.letterbox import Letterbox
from ._darknet import build_darknet

WEIGHTS_URL = "https://pjreddie.com/media/files/yolov3.weights"


def build(variant: str = "", *, weights=None, device="auto", class_names=None, config=None,
          size: int = 416, dtype: str = "fp32", **_):
    return build_darknet(
        "yolov3", lambda width, height: Letterbox(size, pad_value=128), weights=weights,
        weights_url=WEIGHTS_URL, config=config, class_names=class_names, device=device,
        dtype=dtype,
    )
