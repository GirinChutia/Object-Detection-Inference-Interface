"""YOLOv6: vendored letterbox (min-rectangle, stride from model), per-class NMS, rounded int boxes."""

from __future__ import annotations

import numpy as np

from ..detections import Detections
from ..pipeline import Pipeline, _resolve_names, load_coco_names
from ..stages import ModelStage, Postprocessor, PreprocessMeta, Preprocessor
from ..weights import check_weights_path, load_checkpoint

_PKG = "odii._vendor.yolov6"
ALIASES = {"yolov6": _PKG}  # checkpoints pickle `yolov6.*`
WEIGHTS_URL = "https://github.com/meituan/YOLOv6#benchmark"


class Yolov6Preprocessor(Preprocessor):
    output_format = "rgb_float01_nchw"

    def __init__(self, size: int = 640, stride: int = 32):
        self.size, self.stride = size, stride

    def __call__(self, image: np.ndarray, device):
        import torch

        from .._vendor.yolov6.data.data_augment import letterbox

        lb = letterbox(image, self.size, stride=self.stride)[0]
        arr = np.ascontiguousarray(lb.transpose((2, 0, 1))[::-1])
        x = torch.from_numpy(arr).float().to(device) / 255
        return x[None], PreprocessMeta(image.shape[:2], lb.shape[:2])


class Yolov6Postprocessor(Postprocessor):
    input_format = "yolo_xywh_obj_cls"

    def __call__(self, raw, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        from .._vendor.yolov6.utils.nms import non_max_suppression

        det = non_max_suppression(raw, conf_thres=conf, iou_thres=iou)[0]
        if not len(det):
            return Detections.empty()
        # upstream demo rescale (verbatim maths): input shape -> original shape
        in_shape, orig = meta.input_size, meta.orig_size
        ratio = min(in_shape[0] / orig[0], in_shape[1] / orig[1])
        pad = ((in_shape[1] - orig[1] * ratio) / 2, (in_shape[0] - orig[0] * ratio) / 2)
        det[:, [0, 2]] -= pad[0]
        det[:, [1, 3]] -= pad[1]
        det[:, :4] /= ratio
        det[:, 0].clamp_(0, orig[1])
        det[:, 1].clamp_(0, orig[0])
        det[:, 2].clamp_(0, orig[1])
        det[:, 3].clamp_(0, orig[0])
        det = det.detach().cpu().numpy()
        boxes = det[:, :4].round().astype(np.int64)
        return Detections(boxes, det[:, 4], det[:, 5])


class _V6Stage(ModelStage):
    def __call__(self, x):
        import torch

        with torch.no_grad():
            y, _ = self.module(x)
        return y


def _load_model(path):
    import torch

    from .._vendor.yolov6.layers.common import RepVGGBlock
    from .._vendor.yolov6.utils.torch_utils import fuse_model

    ckpt = load_checkpoint(path, aliases=ALIASES)
    model = fuse_model(ckpt["ema" if ckpt.get("ema") else "model"].float()).eval()
    for layer in model.modules():  # upstream `model_switch` to deploy mode
        if isinstance(layer, RepVGGBlock):
            layer.switch_to_deploy()
        elif isinstance(layer, torch.nn.Upsample) and not hasattr(layer, "recompute_scale_factor"):
            layer.recompute_scale_factor = None
    return model.float()


def build(variant: str = "", *, weights=None, device="auto", class_names=None, size: int = 640, **_):
    import warnings

    p = check_weights_path(weights, ".pt", WEIGHTS_URL)
    model = _load_model(p)
    nc = int(model.detect.nc) if hasattr(getattr(model, "detect", None), "nc") else 80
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
    stride = int(model.stride.max())
    stage = _V6Stage(model, input_format="rgb_float01_nchw",
                     output_format="yolo_xywh_obj_cls", num_classes=nc)
    return Pipeline(Yolov6Preprocessor(size, stride), stage, Yolov6Postprocessor(),
                    class_names=names, device=device)
