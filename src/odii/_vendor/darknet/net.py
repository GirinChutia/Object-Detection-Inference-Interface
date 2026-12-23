"""Builds a Darknet network from its .cfg file (the layers YOLOv3 and YOLOv4 use).

Adapted from LibreYOLO (https://github.com/LibreYOLO/libreyolo, commit 9950423b),
MIT License. See LICENSE in this folder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import DarknetConv, DarknetMaxPool, Upsample
from .cfg import CfgLayer


@dataclass
class Head:
    """One ``[yolo]`` section."""

    anchors: list[tuple[float, float]]  # in network input pixels
    num_classes: int
    scale_x_y: float
    new_coords: bool  # the layer before already applied the sigmoid


class DarknetNet(nn.Module):
    def __init__(self, net_options: dict[str, Any], layers_cfg: list[CfgLayer]):
        super().__init__()
        self.input_width = int(net_options.get("width", 416))
        self.input_height = int(net_options.get("height", 416))
        self.heads: list[Head] = []
        self._plan: list[tuple[str, Any]] = []
        self.layers = nn.ModuleList()
        channels: list[int] = []
        prev = int(net_options.get("channels", 3))
        for i, layer in enumerate(layers_cfg):
            kind, module, extra = layer.type, nn.Identity(), None
            if kind == "convolutional":
                size = layer.get_int("size", 1)
                filters = layer.get_int("filters")
                module = DarknetConv(
                    prev, filters, size, layer.get_int("stride", 1),
                    bool(layer.get_int("batch_normalize", 0)),
                    str(layer.get("activation", "linear")),
                    pad=bool(layer.get_int("pad", 0)) or size == 1,
                )
                prev = filters
            elif kind == "maxpool":
                module = DarknetMaxPool(layer.get_int("size", 2), layer.get_int("stride", 2))
            elif kind == "upsample":
                module = Upsample(layer.get_int("stride", 2))
            elif kind == "route":
                sources = [r if r >= 0 else i + r for r in layer.get_int_list("layers")]
                groups = layer.get_int("groups", 1)
                extra = (sources, groups, layer.get_int("group_id", 0))
                prev = sum(channels[s] for s in sources) // groups
            elif kind == "shortcut":
                source = layer.get_int("from")
                extra = (source if source >= 0 else i + source,
                         str(layer.get("activation", "linear")))
            elif kind == "yolo":
                values = layer.get_float_list("anchors")
                pairs = list(zip(values[0::2], values[1::2]))
                mask = layer.get_int_list("mask")
                self.heads.append(Head(
                    [pairs[m] for m in mask] if mask else pairs,
                    layer.get_int("classes", 80),
                    layer.get_float("scale_x_y", 1.0) or 1.0,
                    bool(layer.get_int("new_coords", 0)),
                ))
            elif kind != "dropout":
                raise ValueError(f"Unsupported Darknet layer type: {kind!r}")
            channels.append(prev)
            self.layers.append(module)
            self._plan.append((kind, extra))

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return the feature map in front of each ``[yolo]`` section."""
        outputs: list[torch.Tensor] = []
        heads: list[torch.Tensor] = []
        for module, (kind, extra) in zip(self.layers, self._plan):
            if kind == "route":
                sources, groups, group_id = extra
                feats = [outputs[s] for s in sources]
                y = torch.cat(feats, dim=1) if len(feats) > 1 else feats[0]
                if groups > 1:
                    step = y.shape[1] // groups
                    y = y[:, group_id * step : (group_id + 1) * step]
            elif kind == "shortcut":
                source, activation = extra
                y = outputs[-1] + outputs[source]
                if activation == "leaky":
                    y = F.leaky_relu(y, 0.1)
            elif kind == "yolo":
                y = outputs[-1]
                heads.append(y)
            else:
                y = module(outputs[-1] if outputs else x)
            outputs.append(y)
        return heads

    def load_darknet_weights(self, path) -> None:
        """Read a Darknet ``.weights`` file; every value in it must be used."""
        with open(path, "rb") as file:
            data = file.read()
        major, minor = np.frombuffer(data[:8], dtype=np.int32)
        start = 20 if major * 10 + minor >= 2 else 16  # the "seen" counter is 8 or 4 bytes
        values = np.frombuffer(data[start:], dtype=np.float32, count=(len(data) - start) // 4)
        used = 0

        def fill(tensor: torch.Tensor) -> None:
            nonlocal used
            n = tensor.numel()
            if used + n > values.size:
                raise ValueError("The .weights file is too short for this .cfg.")
            tensor.data.copy_(torch.from_numpy(values[used : used + n].copy()).view_as(tensor))
            used += n

        for module in self.layers:
            if not isinstance(module, DarknetConv):
                continue
            if module.bn is None:
                fill(module.conv.bias)
            else:
                for tensor in (module.bn.bias, module.bn.weight,
                               module.bn.running_mean, module.bn.running_var):
                    fill(tensor)
            fill(module.conv.weight)
        if used != values.size:
            raise ValueError(
                f"The .weights file has {values.size - used} values this .cfg doesn't use."
            )
