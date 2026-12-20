"""YOLOv3 (PyTorch-YOLOv3 / pytorchyolo): upstream `detect_image` split into stages.

Preprocess = upstream DEFAULT_TRANSFORMS (pad to square) + Resize; postprocess = upstream
`non_max_suppression` (per class) + `rescale_boxes`, boxes truncated to int.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..detections import Detections
from ..pipeline import Pipeline
from ..stages import ModelStage, Postprocessor, PreprocessMeta, Preprocessor
from ..weights import check_weights_path
from .yolov4 import _bundled_cfg, darknet_names

WEIGHTS_URL = "https://pjreddie.com/media/files/yolov3.weights"


class SquarePadResize(Preprocessor):
    """BGR -> RGB, pad to square, nearest-neighbour resize to `size`; RGB float 0-1 NCHW."""

    output_format = "rgb_float01_nchw"

    def __init__(self, size: int = 416):
        self.size = size

    def __call__(self, image: np.ndarray, device):
        import cv2
        from torchvision import transforms

        from .._vendor.yolov3.utils.transforms import DEFAULT_TRANSFORMS, Resize

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        x = transforms.Compose([DEFAULT_TRANSFORMS, Resize(self.size)])((rgb, np.zeros((1, 5))))[0]
        return x.unsqueeze(0).to(device), PreprocessMeta(image.shape[:2], (self.size, self.size))


class Yolov3Postprocessor(Postprocessor):
    input_format = "yolo_xywh_obj_cls"

    def __call__(self, raw, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        from .._vendor.yolov3.utils.utils import non_max_suppression, rescale_boxes

        det = non_max_suppression(raw, conf, iou)[0]
        det = rescale_boxes(det, meta.input_size[0], meta.orig_size).cpu().numpy()
        det = det[det[:, 4] >= conf]
        if not len(det):
            return Detections.empty()
        return Detections(np.trunc(det[:, :4]), det[:, 4], det[:, 5])


class _DarknetV3Stage(ModelStage):
    def __call__(self, x):
        import torch

        self.module.eval()
        with torch.no_grad():
            return self.module(x)


def build(variant: str = "", *, weights=None, device="auto", class_names=None, config=None,
          size: int = 416, **_):
    import torch

    from .._vendor.yolov3.models import Darknet
    from .._vendor.yolov3.utils.utils import weights_init_normal

    p = check_weights_path(weights, (".weights", ".pth"), WEIGHTS_URL)
    if config is not None:
        cfg = Path(config)
        if not cfg.is_file():
            raise FileNotFoundError(f"Darknet cfg not found: {cfg}")
        model = Darknet(str(cfg))
    else:
        with _bundled_cfg("yolov3") as f:
            model = Darknet(str(f))
    nc = model.yolo_layers[0].num_classes
    names = darknet_names(class_names, nc)
    model.apply(weights_init_normal)
    if p.suffix.lower() == ".pth":
        model.load_state_dict(torch.load(str(p), map_location="cpu"))
    else:
        model.load_darknet_weights(str(p))
    stage = _DarknetV3Stage(model, input_format="rgb_float01_nchw",
                            output_format="yolo_xywh_obj_cls", num_classes=nc)
    return Pipeline(SquarePadResize(size), stage, Yolov3Postprocessor(), class_names=names, device=device)
