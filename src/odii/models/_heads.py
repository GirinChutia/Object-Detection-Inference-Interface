"""Turn raw network outputs into ``(batch, boxes, 5 + classes)`` rows for ``YoloNMS``.

Each row is centre x, centre y, width and height in input pixels, then objectness
and class probabilities.
"""

from __future__ import annotations

import warnings

import torch
from torch import nn

from ..pipeline import _resolve_names, load_coco_names


def class_names_for(class_names, count: int) -> list[str]:
    if class_names is None:
        if count == 80:
            return load_coco_names()
        warnings.warn(
            f"class_names not given for a {count}-class model; using class_0, class_1, ...",
            stacklevel=4,
        )
        return [f"class_{i}" for i in range(count)]
    names = _resolve_names(class_names)
    if len(names) != count:
        raise ValueError(f"class_names has {len(names)} entries but the model has {count} classes")
    return names


def _grid_boxes(raw: torch.Tensor, anchors: int):
    """Reshape ``(B, anchors * values, H, W)`` and return it with each cell's x and y."""
    batch, channels, height, width = raw.shape
    x = raw.view(batch, anchors, channels // anchors, height, width).permute(0, 1, 3, 4, 2)
    # cast after arange: ONNX Runtime has no half-precision Range
    column = torch.arange(width, device=raw.device).to(raw.dtype).view(1, 1, 1, width)
    row = torch.arange(height, device=raw.device).to(raw.dtype).view(1, 1, height, 1)
    return x, column, row


class AnchorDecoder(nn.Module):
    """Anchor-based YOLO heads.

    ``style="darknet"`` is YOLOv3 and v4: the size is ``anchor * exp(t)`` and
    ``scale_x_y`` widens the range of the centre. ``style="new_coords"`` is a
    Darknet cfg with ``new_coords=1``: the network has applied the sigmoid and
    the size is ``anchor * (2 * t) ** 2``. ``style="v7"`` is YOLOv7: the
    size is ``anchor * (2 * sigmoid(t)) ** 2``.
    """

    def __init__(self, network: nn.Module, anchors, scales, style: str):
        super().__init__()
        self.network, self.style, self.scales = network, style, list(scales)
        for i, pairs in enumerate(anchors):
            self.register_buffer(
                f"anchors{i}", torch.tensor(pairs, dtype=torch.float32), persistent=False
            )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        rows = []
        for i, raw in enumerate(self.network(images)):
            anchors = getattr(self, f"anchors{i}").to(raw.dtype)
            x, column, row = _grid_boxes(raw, anchors.shape[0])
            stride_x = images.shape[3] / raw.shape[3]
            stride_y = images.shape[2] / raw.shape[2]
            anchor_w = anchors[:, 0].view(1, -1, 1, 1)
            anchor_h = anchors[:, 1].view(1, -1, 1, 1)
            if self.style == "new_coords":
                scale = self.scales[i]
                offset = x[..., :2] * scale - (scale - 1) / 2
                centre_x = (offset[..., 0] + column) * stride_x
                centre_y = (offset[..., 1] + row) * stride_y
                w = (x[..., 2] * 2) ** 2 * anchor_w
                h = (x[..., 3] * 2) ** 2 * anchor_h
                scores = x[..., 4:]
            elif self.style == "v7":
                p = x.sigmoid()
                centre_x = (p[..., 0] * 2 - 0.5 + column) * stride_x
                centre_y = (p[..., 1] * 2 - 0.5 + row) * stride_y
                w = (p[..., 2] * 2) ** 2 * anchor_w
                h = (p[..., 3] * 2) ** 2 * anchor_h
                scores = p[..., 4:]
            else:
                scale = self.scales[i]
                offset = x[..., :2].sigmoid() * scale - (scale - 1) / 2
                centre_x = (offset[..., 0] + column) * stride_x
                centre_y = (offset[..., 1] + row) * stride_y
                w = x[..., 2].exp() * anchor_w
                h = x[..., 3].exp() * anchor_h
                scores = x[..., 4:].sigmoid()
            boxes = torch.stack((centre_x, centre_y, w, h), dim=-1)
            rows.append(torch.cat((boxes, scores), dim=-1).flatten(1, 3))
        return torch.cat(rows, dim=1)
