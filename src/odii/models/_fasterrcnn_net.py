"""The network part of a torchvision Faster R-CNN, with one tensor in and two tensors out.

torchvision's forward takes a list of images and works on them one at a time. This one is
vectorised over the batch and returns outputs of a fixed shape, which also suits export.
The backbone, the RPN head and the box head are torchvision's own modules.
"""

from __future__ import annotations

import math

import torch
import torchvision
from torch import nn
from torchvision.models.detection._utils import _topk_min
from torchvision.ops import roi_align


class FasterRCNNNet(nn.Module):
    """Normalized images [B, 3, H, W] to (scores [B, K, C], boxes [B, K, C, 4]).

    The images are zero padded on the right and bottom, and that padding gives each one's real
    size. K is the number of RPN proposals and C the number of classes, background included.
    Scores are softmax probabilities, all zero for a rejected proposal. Boxes are in input
    pixels, clipped to the real image. There is no score threshold or final NMS here.
    """

    def __init__(self, model):
        super().__init__()
        rpn, roi_heads = model.rpn, model.roi_heads
        self.backbone = model.backbone
        self.rpn_head = rpn.head
        self.box_head = roi_heads.box_head
        self.box_predictor = roi_heads.box_predictor
        self.pooler = roi_heads.box_roi_pool  # only its settings are used

        self.pre_nms_top_n = rpn._pre_nms_top_n["testing"]
        self.post_nms_top_n = rpn._post_nms_top_n["testing"]
        self.rpn_nms_thresh = rpn.nms_thresh
        self.rpn_score_thresh = rpn.score_thresh
        self.min_size = rpn.min_size
        self.rpn_box_weights = rpn.box_coder.weights
        self.box_weights = roi_heads.box_coder.weights

        cell_anchors = rpn.anchor_generator.cell_anchors
        self.num_levels = len(cell_anchors)
        for level, anchors in enumerate(cell_anchors):
            self.register_buffer(f"cell_anchors_{level}", anchors.float(), persistent=False)

    def forward(self, x):
        height, width = x.shape[-2:]
        image_h, image_w = self._image_sizes(x)
        features = self.backbone(x)
        proposals, valid = self._proposals(list(features.values()), height, width,
                                           image_h, image_w)

        batch, count = valid.shape
        image_index = torch.arange(batch, device=x.device, dtype=torch.float32)
        image_index = image_index[:, None].expand(-1, count)
        rois = torch.cat([image_index.reshape(-1, 1), proposals.reshape(-1, 4)], dim=1)
        pooled = self._pool(features, rois, height)
        # coordinates and RoIAlign stay float32; the head may have been converted
        pooled = pooled.to(self.box_predictor.cls_score.weight.dtype)
        logits, deltas = self.box_predictor(self.box_head(pooled))

        classes = logits.shape[-1]
        scores = logits.float().softmax(-1).reshape(batch, count, classes)
        scores = scores * valid.to(torch.float32)[..., None]
        deltas = deltas.float().reshape(batch, count, classes, 4)
        boxes = self._decode(deltas, proposals[:, :, None], self.box_weights)
        return scores, self._clip(boxes, image_h, image_w)

    @staticmethod
    def _image_sizes(x):
        """Height and width of each image, up to its last row and column that aren't zero."""
        used = (x != 0).any(1)  # [B, H, W]
        rows = used.any(2).to(torch.float32)
        columns = used.any(1).to(torch.float32)
        row_number = torch.arange(1, x.shape[2] + 1, device=x.device, dtype=torch.float32)
        column_number = torch.arange(1, x.shape[3] + 1, device=x.device, dtype=torch.float32)
        return (rows * row_number).amax(1), (columns * column_number).amax(1)

    def _proposals(self, features, height, width, image_h, image_w):
        """The best `post_nms_top_n` boxes of each image, and which of them are real."""
        objectness, regression = self.rpn_head(features)
        batch = objectness[0].shape[0]
        all_boxes, all_scores, all_levels = [], [], []
        for level, (logits, deltas) in enumerate(zip(objectness, regression)):
            anchors = self._anchors(level, logits.shape[-2:], height, width)
            logits = logits.permute(0, 2, 3, 1).reshape(batch, -1)
            deltas = deltas.permute(0, 2, 3, 1).reshape(batch, -1, 4)
            k = _topk_min(logits, self.pre_nms_top_n, 1)
            best, index = logits.float().topk(k, dim=1)
            deltas = deltas.gather(1, index[..., None].expand(-1, -1, 4)).float()
            all_boxes.append(self._decode(deltas, anchors[index], self.rpn_box_weights))
            all_scores.append(best.sigmoid())
            all_levels.append(torch.full_like(best, float(level)))
        boxes = self._clip(torch.cat(all_boxes, 1), image_h, image_w)
        scores = torch.cat(all_scores, 1)
        levels = torch.cat(all_levels, 1)

        big_enough = ((boxes[..., 2] - boxes[..., 0]) >= self.min_size) & (
            (boxes[..., 3] - boxes[..., 1]) >= self.min_size
        )
        # -1 marks a rejected box; real scores are probabilities
        rejected = torch.full_like(scores, -1.0)
        scores = torch.where(big_enough & (scores >= self.rpn_score_thresh), scores, rejected)
        kept = self._nms_per_level(boxes, scores, levels, height + width + 1)
        scores = torch.where(kept, scores, rejected)

        k = _topk_min(scores, self.post_nms_top_n, 1)
        scores, index = scores.topk(k, dim=1)
        boxes = boxes.gather(1, index[..., None].expand(-1, -1, 4))
        return boxes, scores > -0.5

    def _nms_per_level(self, boxes, scores, levels, span):
        """Which boxes survive NMS within their image and level, as one op for the batch.

        Each (image, level) group is moved `span` pixels from the others, so none overlap.
        """
        image = torch.arange(boxes.shape[0], device=boxes.device, dtype=torch.float32)[:, None]
        offset = (image * self.num_levels + levels) * span
        keep = torchvision.ops.nms(
            (boxes + offset[..., None]).reshape(-1, 4), scores.reshape(-1), self.rpn_nms_thresh
        )
        flat = scores.reshape(-1)
        mask = torch.zeros_like(flat).scatter(0, keep, torch.ones_like(keep, dtype=flat.dtype))
        return mask.reshape(scores.shape) > 0

    def _anchors(self, level, grid, height, width):
        """Anchors of one feature map, [positions * anchors per position, 4]."""
        cell = getattr(self, f"cell_anchors_{level}").float()
        rows, columns = grid
        ys = torch.arange(rows, device=cell.device, dtype=torch.float32) * (height // rows)
        xs = torch.arange(columns, device=cell.device, dtype=torch.float32) * (width // columns)
        y, x = torch.meshgrid(ys, xs, indexing="ij")
        shifts = torch.stack((x, y, x, y), dim=-1).reshape(-1, 1, 4)
        return (shifts + cell[None]).reshape(-1, 4)

    @staticmethod
    def _decode(deltas, references, weights):
        """Apply box regression deltas to reference boxes (xyxy)."""
        ref_w = references[..., 2] - references[..., 0]
        ref_h = references[..., 3] - references[..., 1]
        center_x = references[..., 0] + 0.5 * ref_w
        center_y = references[..., 1] + 0.5 * ref_h
        limit = math.log(1000.0 / 16)  # keeps exp() finite, as torchvision's box coder does
        center_x = deltas[..., 0] / weights[0] * ref_w + center_x
        center_y = deltas[..., 1] / weights[1] * ref_h + center_y
        half_w = (deltas[..., 2] / weights[2]).clamp(max=limit).exp() * ref_w * 0.5
        half_h = (deltas[..., 3] / weights[3]).clamp(max=limit).exp() * ref_h * 0.5
        return torch.stack(
            (center_x - half_w, center_y - half_h, center_x + half_w, center_y + half_h), dim=-1
        )

    @staticmethod
    def _clip(boxes, image_h, image_w):
        """Clip boxes [B, ..., 4] to their image's real size."""
        shape = [-1] + [1] * (boxes.dim() - 2)
        h, w = image_h.reshape(shape), image_w.reshape(shape)
        limits = (w, h, w, h)
        return torch.stack(
            [torch.minimum(boxes[..., i].clamp(min=0), limits[i]) for i in range(4)], dim=-1
        )

    def _pool(self, features, rois, height):
        """RoIAlign each box on the feature level that matches its area."""
        pooler = self.pooler
        maps = [v for k, v in features.items() if k in pooler.featmap_names]
        scales = [2.0 ** round(math.log2(int(f.shape[-2]) / int(height))) for f in maps]

        def align(i, boxes):
            return roi_align(maps[i].float(), boxes, pooler.output_size, scales[i],
                             pooler.sampling_ratio)

        if len(maps) == 1:
            return align(0, rois)
        lowest, highest = -math.log2(scales[0]), -math.log2(scales[-1])
        area = (rois[:, 3] - rois[:, 1]) * (rois[:, 4] - rois[:, 2])
        # the FPN paper's eq. 1: a 224 px box belongs to level 4
        level = torch.floor(4 + torch.log2(torch.sqrt(area) / 224) + 1e-6)
        level = level.clamp(lowest, highest) - lowest

        pooled, order = [], []
        for i in range(len(maps)):
            index = torch.where(level == i)[0]
            pooled.append(align(i, rois[index]))
            order.append(index)
        order = torch.cat(order)
        # position of each box in the level-by-level result
        position = torch.zeros_like(order).scatter(
            0, order, torch.arange(order.shape[0], device=order.device)
        )
        return torch.cat(pooled)[position]
