from __future__ import annotations

import numpy as np

from ..detections import Detections
from ..stages import Postprocessor, PreprocessMeta


class YoloNMS(Postprocessor):
    """(1, N, 5+C) rows of [cx, cy, w, h, obj, cls...] -> NMS -> Detections in original pixels.

    Undoes a Letterbox-style PreprocessMeta (ratio + pad). Boxes stay float unless
    `round_boxes` is set.
    """

    input_format = "yolo_xywh_obj_cls"

    def __init__(self, agnostic: bool = False, round_boxes: bool = False):
        self.agnostic, self.round_boxes = agnostic, round_boxes

    def __call__(self, raw, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        import torch
        import torchvision

        pred = (raw[0] if isinstance(raw, (tuple, list)) else raw)[0]
        if pred.shape[0] == 0:
            return Detections.empty()
        scores_all = pred[:, 5:] * pred[:, 4:5]
        scores, cls = scores_all.max(1)
        keep = scores >= conf
        pred, scores, cls = pred[keep], scores[keep], cls[keep]
        if len(pred) == 0:
            return Detections.empty()
        xy, wh = pred[:, :2], pred[:, 2:4]
        boxes = torch.cat([xy - wh / 2, xy + wh / 2], 1)
        idx = torchvision.ops.nms(boxes, scores, iou) if self.agnostic else (
            torchvision.ops.batched_nms(boxes, scores, cls, iou)
        )
        b = boxes[idx].float().cpu().numpy()
        b[:, [0, 2]] = (b[:, [0, 2]] - meta.pad[0]) / meta.ratio[0]
        b[:, [1, 3]] = (b[:, [1, 3]] - meta.pad[1]) / meta.ratio[1]
        h, w = meta.orig_size
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
        if self.round_boxes:
            b = np.round(b)
        return Detections(b, scores[idx].float().cpu().numpy(), cls[idx].cpu().numpy())
