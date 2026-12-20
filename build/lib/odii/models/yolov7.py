"""YOLOv7: vendored letterbox (stride 32, minimum rectangle), vendored NMS (class-agnostic)."""

from __future__ import annotations

import numpy as np
from torch import nn

from ..detections import Detections
from ..pipeline import Pipeline, _resolve_names, load_coco_names
from ..stages import ModelStage, Postprocessor, PreprocessMeta, Preprocessor
from ..weights import check_weights_path, load_checkpoint

_PKG = "odii._vendor.yolov7"
# Checkpoints pickle `models.yolo.Model`, `models.common.*`, `utils.*` as top-level names.
ALIASES = {"models": f"{_PKG}.models", "utils": f"{_PKG}.utils"}
WEIGHTS_URL = "https://github.com/WongKinYiu/yolov7#performance"


class Yolov7Preprocessor(Preprocessor):
    output_format = "rgb_float01_nchw"

    def __init__(self, size: int = 640, stride: int = 32):
        self.size, self.stride = size, stride

    def __call__(self, image: np.ndarray, device):
        import torch

        from .._vendor.yolov7.utils.datasets import letterbox

        lb, ratio, (dw, dh) = letterbox(image, self.size, stride=self.stride)
        arr = np.ascontiguousarray(lb[:, :, ::-1].transpose(2, 0, 1))
        x = torch.from_numpy(arr).to(device).float() / 255.0
        meta = PreprocessMeta(image.shape[:2], lb.shape[:2], ratio, (dw, dh))
        return x.unsqueeze(0), meta


class Yolov7Postprocessor(Postprocessor):
    input_format = "yolo_xywh_obj_cls"

    def __init__(self, agnostic: bool = True):
        self.agnostic = agnostic

    def __call__(self, raw, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        from .._vendor.yolov7.utils.general import non_max_suppression, scale_coords

        pred = raw[0] if isinstance(raw, (tuple, list)) else raw
        det = non_max_suppression(pred, conf, iou, classes=None, agnostic=self.agnostic)[0]
        if not len(det):
            return Detections.empty()
        det[:, :4] = scale_coords(meta.input_size, det[:, :4], meta.orig_size).round()
        det = det.flip(0).cpu().numpy()  # upstream wrapper iterates reversed(det)
        det = det[det[:, 4] >= conf]
        return Detections(det[:, :4].astype(np.int64), det[:, 4], det[:, 5])


def _load_model(path):
    ckpt = load_checkpoint(path, aliases=ALIASES)
    model = ckpt["ema" if ckpt.get("ema") else "model"].float().fuse().eval()
    for m in model.modules():  # upstream compatibility updates
        if type(m) in (nn.Hardswish, nn.LeakyReLU, nn.ReLU, nn.ReLU6, nn.SiLU):
            m.inplace = True
        elif type(m) is nn.Upsample:
            m.recompute_scale_factor = None
    return model


def build(variant: str = "", *, weights=None, device="auto", class_names=None, size: int = 640, **_):
    import warnings

    p = check_weights_path(weights, ".pt", WEIGHTS_URL)
    model = _load_model(p)
    nc = int(model.nc) if hasattr(model, "nc") else len(model.names)
    if class_names is None:
        if nc == 80:
            names = load_coco_names()
        else:
            warnings.warn(f"class_names not given for a {nc}-class model; "
                          "using class_0, class_1, ...", stacklevel=3)
            names = [f"class_{i}" for i in range(nc)]
    else:
        names = _resolve_names(class_names)
    if len(names) != nc:
        raise ValueError(f"class_names has {len(names)} entries but the checkpoint has {nc} classes")
    stage = _V7Stage(model, input_format="rgb_float01_nchw",
                     output_format="yolo_xywh_obj_cls", num_classes=nc)
    return Pipeline(Yolov7Preprocessor(size), stage, Yolov7Postprocessor(), class_names=names, device=device)


class _V7Stage(ModelStage):
    def __call__(self, x):
        import torch

        with torch.no_grad():
            return self.module(x, augment=False)[0]
