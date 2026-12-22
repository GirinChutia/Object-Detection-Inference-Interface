"""YOLOv6: pure-NumPy/OpenCV letterbox (min-rectangle or fixed square), per-class NMS, rounded int boxes."""

from __future__ import annotations

import sys

import cv2
import numpy as np

from .._kernels import batched_nms
from ..detections import Detections
from ..pipeline import Pipeline, _resolve_names, load_coco_names
from ..stages import ModelStage, Postprocessor, PreprocessMeta, Preprocessor
from ..weights import check_weights_path, load_checkpoint

_PKG = "odii._vendor.yolov6"
ALIASES = {"yolov6": _PKG}  # checkpoints pickle `yolov6.*`
WEIGHTS_URL = "https://github.com/meituan/YOLOv6#benchmark"
_MAX_DET = 300
_MAX_NMS = 30000


def _letterbox_params(h: int, w: int, new_shape: tuple[int, int], stride: int, auto: bool):
    r = min(new_shape[0] / h, new_shape[1] / w)
    nw, nh = round(w * r), round(h * r)
    dw, dh = new_shape[1] - nw, new_shape[0] - nh
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    dw /= 2
    dh /= 2
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    return r, (nw, nh), (dw, dh), (top, bottom, left, right)


def _fill_letterbox(
    image: np.ndarray,
    new_shape: tuple[int, int],
    stride: int,
    auto: bool,
    dst: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[int, int], tuple[float, float], tuple[float, float]]:
    h, w = image.shape[:2]
    r, (nw, nh), (dw, dh), (top, bottom, left, right) = _letterbox_params(
        h, w, new_shape, stride, auto
    )
    out_h, out_w = nh + top + bottom, nw + left + right
    if dst is None:
        dst = np.empty((3, out_h, out_w), dtype=np.float32)
    resized = (
        cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        if (w, h) != (nw, nh)
        else image
    )
    if top > 0:
        dst[:, :top, :] = 114.0
    if bottom > 0:
        dst[:, top + nh :, :] = 114.0
    if left > 0:
        dst[:, top : top + nh, :left] = 114.0
    if right > 0:
        dst[:, top : top + nh, left + nw :] = 114.0
    dst[:, top : top + nh, left : left + nw] = resized[:, :, ::-1].transpose(2, 0, 1)
    return dst, (out_h, out_w), (r, r), (float(dw), float(dh))


class Yolov6Preprocessor(Preprocessor):
    output_format = "rgb_float01_nchw"

    def __init__(self, size: int = 640, stride: int = 32, fixed_size: bool = False):
        self.size = size
        self.stride = stride
        self.fixed_size = fixed_size

    def _new_shape(self) -> tuple[int, int]:
        if isinstance(self.size, int):
            return (self.size, self.size)
        return (int(self.size[0]), int(self.size[1]))

    def __call__(self, image: np.ndarray, device=None) -> tuple[np.ndarray, PreprocessMeta]:
        auto = not self.fixed_size
        arr, (out_h, out_w), _, _ = _fill_letterbox(
            image, self._new_shape(), self.stride, auto
        )
        out = arr[None]
        out /= 255.0
        return out, PreprocessMeta(image.shape[:2], (out_h, out_w))

    def pre_batch(self, images, device=None):
        imgs = list(images)
        new_shape = self._new_shape()
        if not imgs:
            if self.fixed_size:
                return np.empty((0, 3, new_shape[0], new_shape[1]), dtype=np.float32), []
            return [], []
        if self.fixed_size:
            batch = np.empty((len(imgs), 3, new_shape[0], new_shape[1]), dtype=np.float32)
            metas: list[PreprocessMeta] = []
            for i, image in enumerate(imgs):
                _, (out_h, out_w), _, _ = _fill_letterbox(
                    image, new_shape, self.stride, False, dst=batch[i]
                )
                metas.append(PreprocessMeta(image.shape[:2], (out_h, out_w)))
            batch /= 255.0
            return batch, metas
        xs: list[np.ndarray] = []
        metas = []
        for image in imgs:
            x, meta = self(image, device)
            xs.append(x)
            metas.append(meta)
        if all(x.shape == xs[0].shape for x in xs[1:]):
            return np.concatenate(xs, axis=0), metas
        return xs, metas


class Yolov6Postprocessor(Postprocessor):
    input_format = "yolo_xywh_obj_cls"

    def _post_single(self, pred, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        if pred.shape[0] == 0:
            return Detections.empty()

        torch = sys.modules.get("torch")
        if torch is not None and isinstance(pred, torch.Tensor):
            obj = pred[:, 4]
            cls_max = pred[:, 5:].max(dim=1).values
            cand = (obj > conf) & (cls_max > conf)
            if not bool(cand.any()):
                return Detections.empty()
            x = pred[cand]
            cls_scores = x[:, 5:] * x[:, 4:5]
            scores_t, cls_t = cls_scores.max(dim=1)
            keep = scores_t > conf
            if not bool(keep.any()):
                return Detections.empty()
            boxes_t = x[keep, :4]
            scores_t = scores_t[keep]
            cls_t = cls_t[keep]
            if scores_t.shape[0] > _MAX_NMS:
                order = scores_t.argsort(descending=True)[:_MAX_NMS]
                boxes_t = boxes_t[order]
                scores_t = scores_t[order]
                cls_t = cls_t[order]
            boxes_np = boxes_t.float().cpu().numpy()
            scores_np = scores_t.float().cpu().numpy()
            cls_np = cls_t.cpu().numpy()
        else:
            pred_arr = np.asarray(pred, dtype=np.float32)
            cand = (pred_arr[:, 4] > conf) & (pred_arr[:, 5:].max(axis=1) > conf)
            if not np.any(cand):
                return Detections.empty()
            x = pred_arr[cand]
            cls_scores = x[:, 5:] * x[:, 4:5]
            cls_all = cls_scores.argmax(axis=1)
            scores_all = cls_scores[np.arange(x.shape[0]), cls_all]
            keep = scores_all > conf
            if not np.any(keep):
                return Detections.empty()
            boxes_np = x[keep, :4]
            scores_np = scores_all[keep]
            cls_np = cls_all[keep]
            if scores_np.shape[0] > _MAX_NMS:
                order = np.argsort(-scores_np)[:_MAX_NMS]
                boxes_np = boxes_np[order]
                scores_np = scores_np[order]
                cls_np = cls_np[order]

        xy, half_wh = boxes_np[:, :2], boxes_np[:, 2:4] * np.float32(0.5)
        xyxy = np.concatenate([xy - half_wh, xy + half_wh], axis=1)
        idx = batched_nms(xyxy, scores_np, cls_np, iou)[:_MAX_DET]
        if idx.size == 0:
            return Detections.empty()

        # upstream demo rescale (verbatim maths): input shape -> original shape
        in_shape, orig = meta.input_size, meta.orig_size
        ratio = min(in_shape[0] / orig[0], in_shape[1] / orig[1])
        pad = ((in_shape[1] - orig[1] * ratio) / 2, (in_shape[0] - orig[0] * ratio) / 2)
        boxes = xyxy[idx].astype(np.float32, copy=True)
        boxes[:, [0, 2]] -= pad[0]
        boxes[:, [1, 3]] -= pad[1]
        boxes /= ratio
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, orig[1])
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, orig[0])
        return Detections(boxes.round().astype(np.int64), scores_np[idx], cls_np[idx])

    def __call__(self, raw, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        return self._post_single(raw[0], meta, conf, iou)

    def post_batch(
        self, raw, metas: list[PreprocessMeta], conf: float, iou: float
    ) -> list[Detections]:
        return [self._post_single(raw[i], meta, conf, iou) for i, meta in enumerate(metas)]


class _V6Stage(ModelStage):
    def __call__(self, x):
        y, _ = super().__call__(x)
        return y


def _load_model(path, trust: bool = False):
    import torch

    ckpt = load_checkpoint(path, aliases=ALIASES, trust=trust)  # fails before the vendor imports

    from .._vendor.yolov6.layers.common import RepVGGBlock
    from .._vendor.yolov6.utils.torch_utils import fuse_model

    model = fuse_model(ckpt["ema" if ckpt.get("ema") else "model"].float()).eval()
    for layer in model.modules():  # upstream `model_switch` to deploy mode
        if isinstance(layer, RepVGGBlock):
            layer.switch_to_deploy()
        elif isinstance(layer, torch.nn.Upsample) and not hasattr(layer, "recompute_scale_factor"):
            layer.recompute_scale_factor = None
    return model.float()


def build(variant: str = "", *, weights=None, device="auto", class_names=None, size: int = 640,
          dtype: str = "fp32", fixed_size: bool = False, trust: bool = False, **_):
    import warnings

    p = check_weights_path(weights, ".pt", WEIGHTS_URL)
    model = _load_model(p, trust)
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
                     output_format="yolo_xywh_obj_cls", num_classes=nc, dtype=dtype)
    return Pipeline(Yolov6Preprocessor(size, stride, fixed_size=fixed_size), stage,
                    Yolov6Postprocessor(), class_names=names, device=device, dtype=dtype)
