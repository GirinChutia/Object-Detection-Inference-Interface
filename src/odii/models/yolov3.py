"""YOLOv3 (PyTorch-YOLOv3 / pytorchyolo): upstream `detect_image` split into stages.

Preprocess = pure-NumPy/OpenCV square zero-pad + nearest-neighbor resize matching upstream
DEFAULT_TRANSFORMS + Resize; postprocess = on-device-filtered batched NMS (per class) +
`rescale_boxes`, boxes truncated to int.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .._kernels import batched_nms
from ..detections import Detections
from ..pipeline import Pipeline
from ..stages import ModelStage, Postprocessor, PreprocessMeta, Preprocessor
from ..weights import check_weights_path, load_checkpoint
from .yolov4 import _bundled_cfg, darknet_names

WEIGHTS_URL = "https://pjreddie.com/media/files/yolov3.weights"
_MAX_DET = 300
_MAX_NMS = 30000


class SquarePadResize(Preprocessor):
    """BGR -> RGB, zero-pad to square, nearest-neighbour resize to `size`; RGB float 0-1 NCHW."""

    output_format = "rgb_float01_nchw"
    fixed_size = True

    def __init__(self, size: int = 416):
        self.size = size
        self._dst_grid = np.arange(size, dtype=np.float32)

    def _fill_one(self, image: np.ndarray, dst: np.ndarray) -> PreprocessMeta:
        h, w = image.shape[:2]
        s = max(h, w)
        top = (s - h) // 2
        left = (s - w) // 2

        # Match PyTorch F.interpolate(..., mode="nearest") index mapping exactly.
        scale = np.float32(s / self.size)
        idx = np.minimum((self._dst_grid * scale).astype(np.int64), s - 1)
        ym = (idx >= top) & (idx < top + h)
        xm = (idx >= left) & (idx < left + w)
        y_nz = np.flatnonzero(ym)
        x_nz = np.flatnonzero(xm)
        if y_nz.size and x_nz.size:
            y0, y1 = int(y_nz[0]), int(y_nz[-1]) + 1
            x0, x1 = int(x_nz[0]), int(x_nz[-1]) + 1
            ys = idx[ym] - top
            xs = idx[xm] - left
            dst[:, y0:y1, x0:x1] = image[np.ix_(ys, xs)][:, :, ::-1].transpose(2, 0, 1)
        return PreprocessMeta((h, w), (self.size, self.size))

    def __call__(self, image: np.ndarray, device=None) -> tuple[np.ndarray, PreprocessMeta]:
        out = np.zeros((1, 3, self.size, self.size), dtype=np.float32)
        meta = self._fill_one(image, out[0])
        out /= 255.0
        return out, meta

    def pre_batch(self, images, device=None) -> tuple[np.ndarray, list[PreprocessMeta]]:
        imgs = list(images)
        if not imgs:
            return np.empty((0, 3, self.size, self.size), dtype=np.float32), []
        batch = np.zeros((len(imgs), 3, self.size, self.size), dtype=np.float32)
        metas: list[PreprocessMeta] = []
        for i, image in enumerate(imgs):
            metas.append(self._fill_one(image, batch[i]))
        batch /= 255.0
        return batch, metas


class Yolov3Postprocessor(Postprocessor):
    input_format = "yolo_xywh_obj_cls"

    def _post_single(self, pred, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        if pred.shape[0] == 0:
            return Detections.empty()

        nc = pred.shape[1] - 5
        multi_label = nc > 1

        torch = sys.modules.get("torch")
        if torch is not None and isinstance(pred, torch.Tensor):
            x = pred[pred[:, 4] > conf]
            if x.shape[0] == 0:
                return Detections.empty()
            cls_scores = x[:, 5:] * x[:, 4:5]
            if multi_label:
                box_idx, cls_idx = (cls_scores > conf).nonzero(as_tuple=False).T
                if box_idx.shape[0] == 0:
                    return Detections.empty()
                boxes_t = x[box_idx, :4]
                scores_t = cls_scores[box_idx, cls_idx]
                cls_t = cls_idx
            else:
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
            x = pred_arr[pred_arr[:, 4] > conf]
            if x.shape[0] == 0:
                return Detections.empty()
            cls_scores = x[:, 5:] * x[:, 4:5]
            if multi_label:
                box_idx, cls_idx = np.nonzero(cls_scores > conf)
                if box_idx.size == 0:
                    return Detections.empty()
                boxes_np = x[box_idx, :4]
                scores_np = cls_scores[box_idx, cls_idx]
                cls_np = cls_idx
            else:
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

        # Upstream `rescale_boxes` verbatim math (float32).
        orig_h, orig_w = meta.orig_size
        current_dim = meta.input_size[0]
        max_dim = max(orig_h, orig_w)
        pad_x = max(orig_h - orig_w, 0) * (current_dim / max_dim)
        pad_y = max(orig_w - orig_h, 0) * (current_dim / max_dim)
        unpad_h = current_dim - pad_y
        unpad_w = current_dim - pad_x
        boxes = xyxy[idx].astype(np.float32, copy=True)
        boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - pad_x // 2) / unpad_w) * orig_w
        boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - pad_y // 2) / unpad_h) * orig_h
        scores_out = scores_np[idx]
        cls_out = cls_np[idx]
        return Detections(np.trunc(boxes), scores_out, cls_out)

    def __call__(self, raw, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        return self._post_single(raw[0], meta, conf, iou)

    def post_batch(
        self, raw, metas: list[PreprocessMeta], conf: float, iou: float
    ) -> list[Detections]:
        return [self._post_single(raw[i], meta, conf, iou) for i, meta in enumerate(metas)]


class _DarknetV3Stage(ModelStage):
    """Inherits ModelStage inference_mode(), device transfer, and dtype autocast handling."""


def build(variant: str = "", *, weights=None, device="auto", class_names=None, config=None,
          size: int = 416, dtype: str = "fp32", trust: bool = False, **_):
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
        model.load_state_dict(load_checkpoint(p, trust=trust))
    else:
        model.load_darknet_weights(str(p))
    stage = _DarknetV3Stage(model, input_format="rgb_float01_nchw",
                            output_format="yolo_xywh_obj_cls", num_classes=nc,
                            dtype=dtype)
    return Pipeline(SquarePadResize(size), stage, Yolov3Postprocessor(), class_names=names,
                    device=device, dtype=dtype)
