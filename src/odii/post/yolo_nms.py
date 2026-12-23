from __future__ import annotations

import sys

import numpy as np

from ..detections import Detections
from ..stages import Postprocessor, PreprocessMeta
from .fusion import _VALID_MERGERS, merge_boxes


class YoloNMS(Postprocessor):
    """(B, N, 5+C) rows of [cx, cy, w, h, obj, cls...] -> NMS -> Detections in original pixels.

    Accepts either a NumPy array (torch-free) or a torch Tensor (filters by ``conf``
    on-device before transferring to CPU NumPy). Undoes a Letterbox-style
    PreprocessMeta (ratio + pad). Boxes stay float unless ``round_boxes`` is set.
    """

    input_format = "yolo_xywh_obj_cls"

    def __init__(
        self,
        agnostic: bool = False,
        round_boxes: bool = False,
        merger: str = "nms",
        max_det: int = 300,
        max_nms: int = 30000,
    ):
        if merger not in _VALID_MERGERS:
            raise ValueError(
                f"Unknown merger {merger!r}. Expected one of {_VALID_MERGERS}."
            )
        self.agnostic, self.round_boxes, self.merger = agnostic, round_boxes, merger
        self.max_det, self.max_nms = max_det, max_nms

    def _post_single(self, pred, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        if pred.shape[0] == 0:
            return Detections.empty()

        torch = sys.modules.get("torch")
        if torch is not None and isinstance(pred, torch.Tensor):
            scores_all = pred[:, 5:] * pred[:, 4:5]
            scores, cls = scores_all.max(1)
            keep = scores >= conf
            pred, scores, cls = pred[keep], scores[keep], cls[keep]
            if pred.shape[0] == 0:
                return Detections.empty()
            pred_np = pred[:, :4].float().cpu().numpy()
            scores_np = scores.float().cpu().numpy()
            cls_np = cls.cpu().numpy()
        else:
            pred_arr = np.asarray(pred, dtype=np.float32)
            scores_all = pred_arr[:, 5:] * pred_arr[:, 4:5]
            cls_np = scores_all.argmax(axis=1)
            scores_np = scores_all[np.arange(pred_arr.shape[0]), cls_np]
            keep = scores_np >= conf
            if not np.any(keep):
                return Detections.empty()
            pred_np = pred_arr[keep, :4]
            scores_np = scores_np[keep]
            cls_np = cls_np[keep]

        if scores_np.shape[0] > self.max_nms:  # NMS slows down badly on very long lists
            top = np.argsort(-scores_np, kind="stable")[: self.max_nms]
            pred_np, scores_np, cls_np = pred_np[top], scores_np[top], cls_np[top]

        xy, wh = pred_np[:, :2], pred_np[:, 2:4]
        boxes = np.concatenate([xy - wh * 0.5, xy + wh * 0.5], axis=1)
        idx, final_scores = merge_boxes(
            boxes,
            scores_np,
            cls_np,
            iou_threshold=iou,
            method=self.merger,
            agnostic=self.agnostic,
            score_threshold=conf,
        )
        if len(idx) > self.max_det:
            top = np.argsort(-final_scores, kind="stable")[: self.max_det]
            idx, final_scores = idx[top], final_scores[top]
        b = boxes[idx].astype(np.float32, copy=True)
        b[:, [0, 2]] = (b[:, [0, 2]] - meta.pad[0]) / meta.ratio[0]
        b[:, [1, 3]] = (b[:, [1, 3]] - meta.pad[1]) / meta.ratio[1]
        h, w = meta.orig_size
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
        if self.round_boxes:
            b = np.round(b)
        return Detections(b, final_scores.astype(np.float32, copy=False), cls_np[idx])

    def __call__(self, raw, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        batch = raw[0] if isinstance(raw, (tuple, list)) else raw
        return self._post_single(batch[0], meta, conf, iou)

    def post_batch(self, raw, metas: list[PreprocessMeta], conf: float, iou: float) -> list[Detections]:
        batch = raw[0] if isinstance(raw, (tuple, list)) else raw
        return [self._post_single(batch[i], meta, conf, iou) for i, meta in enumerate(metas)]
