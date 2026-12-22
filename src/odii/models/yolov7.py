"""YOLOv7: pure-NumPy/OpenCV letterbox (stride 32, min-rectangle or fixed square), batched NMS (class-agnostic)."""

from __future__ import annotations

import sys

import numpy as np

from .._kernels import batched_nms, nms
from ..detections import Detections
from ..pipeline import Pipeline, _resolve_names, load_coco_names
from ..stages import ModelStage, Postprocessor, PreprocessMeta, Preprocessor
from ..weights import check_weights_path, load_checkpoint
from .yolov6 import _fill_letterbox

_PKG = "odii._vendor.yolov7"
# Checkpoints pickle `models.yolo.Model`, `models.common.*`, `utils.*` as top-level names.
ALIASES = {"models": f"{_PKG}.models", "utils": f"{_PKG}.utils"}
WEIGHTS_URL = "https://github.com/WongKinYiu/yolov7#performance"
_MAX_DET = 300
_MAX_NMS = 30000


class Yolov7Preprocessor(Preprocessor):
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
        arr, (out_h, out_w), ratio, pad = _fill_letterbox(
            image, self._new_shape(), self.stride, auto
        )
        out = arr[None]
        out /= 255.0
        meta = PreprocessMeta(image.shape[:2], (out_h, out_w), ratio, pad)
        return out, meta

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
                _, (out_h, out_w), ratio, pad = _fill_letterbox(
                    image, new_shape, self.stride, False, dst=batch[i]
                )
                metas.append(PreprocessMeta(image.shape[:2], (out_h, out_w), ratio, pad))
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


class Yolov7Postprocessor(Postprocessor):
    input_format = "yolo_xywh_obj_cls"

    def __init__(self, agnostic: bool = True):
        self.agnostic = agnostic

    def _post_single(self, pred, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        if pred.shape[0] == 0:
            return Detections.empty()

        nc = pred.shape[1] - 5
        torch = sys.modules.get("torch")
        if torch is not None and isinstance(pred, torch.Tensor):
            x = pred[pred[:, 4] > conf]
            if x.shape[0] == 0:
                return Detections.empty()
            if nc == 1:
                scores_t = x[:, 4]
                cls_t = torch.zeros_like(scores_t, dtype=torch.int64)
            else:
                cls_scores = x[:, 5:] * x[:, 4:5]
                scores_t, cls_t = cls_scores.max(dim=1)
                keep = scores_t > conf
                if not bool(keep.any()):
                    return Detections.empty()
                x = x[keep]
                scores_t = scores_t[keep]
                cls_t = cls_t[keep]
            boxes_t = x[:, :4]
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
            x = pred_arr[pred_arr[:, 4] > conf]
            if x.shape[0] == 0:
                return Detections.empty()
            if nc == 1:
                scores_np = x[:, 4]
                cls_np = np.zeros(x.shape[0], dtype=np.int64)
                boxes_np = x[:, :4]
            else:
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
        if self.agnostic:
            idx = nms(xyxy, scores_np, iou)[:_MAX_DET]
        else:
            idx = batched_nms(xyxy, scores_np, cls_np, iou)[:_MAX_DET]
        if idx.size == 0:
            return Detections.empty()

        # Upstream `scale_coords` verbatim math + `.round()` + `.flip(0)`.
        in_shape, orig = meta.input_size, meta.orig_size
        gain = min(in_shape[0] / orig[0], in_shape[1] / orig[1])
        pad = ((in_shape[1] - orig[1] * gain) / 2, (in_shape[0] - orig[0] * gain) / 2)
        idx = idx[::-1]
        boxes = xyxy[idx].astype(np.float32, copy=True)
        boxes[:, [0, 2]] -= pad[0]
        boxes[:, [1, 3]] -= pad[1]
        boxes /= gain
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, orig[1])
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, orig[0])
        return Detections(boxes.round().astype(np.int64), scores_np[idx], cls_np[idx])

    def __call__(self, raw, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        pred = raw[0] if isinstance(raw, (tuple, list)) else raw
        return self._post_single(pred[0], meta, conf, iou)

    def post_batch(
        self, raw, metas: list[PreprocessMeta], conf: float, iou: float
    ) -> list[Detections]:
        pred = raw[0] if isinstance(raw, (tuple, list)) else raw
        return [self._post_single(pred[i], meta, conf, iou) for i, meta in enumerate(metas)]


def _load_model(path, trust: bool = False):
    from torch import nn

    ckpt = load_checkpoint(path, aliases=ALIASES, trust=trust)
    model = ckpt["ema" if ckpt.get("ema") else "model"].float().fuse().eval()
    for m in model.modules():  # upstream compatibility updates
        if type(m) in (nn.Hardswish, nn.LeakyReLU, nn.ReLU, nn.ReLU6, nn.SiLU):
            m.inplace = True
        elif type(m) is nn.Upsample:
            m.recompute_scale_factor = None
    return model


def build(variant: str = "", *, weights=None, device="auto", class_names=None, size: int = 640,
          dtype: str = "fp32", fixed_size: bool = False, trust: bool = False, **_):
    import warnings

    p = check_weights_path(weights, ".pt", WEIGHTS_URL)
    model = _load_model(p, trust)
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
                     output_format="yolo_xywh_obj_cls", num_classes=nc, dtype=dtype)
    return Pipeline(Yolov7Preprocessor(size, fixed_size=fixed_size), stage, Yolov7Postprocessor(),
                    class_names=names, device=device, dtype=dtype)


class _V7Stage(ModelStage):
    def __call__(self, x):
        return super().__call__(x)[0]
