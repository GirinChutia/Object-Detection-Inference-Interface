"""Layers shared by ODII's YOLOv7 and YOLOv9 networks.

Every layer takes its sizes from the shapes in the weights file, and its attribute
names match the names in that file, so the file loads without renaming.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ConvBN(nn.Module):
    """Convolution, batch norm and, unless ``act`` is False, SiLU."""

    def __init__(self, shapes, name: str, stride: int = 1, act: bool = True, groups: int = 1):
        super().__init__()
        out_channels, in_channels, kernel = shapes[f"{name}.conv.weight"][:3]
        self.conv = nn.Conv2d(in_channels * groups, out_channels, kernel, stride,
                              kernel // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-3)
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class RepConv(nn.Module):
    """A 3x3 and a 1x1 convolution side by side, added and then activated."""

    def __init__(self, shapes, name: str):
        super().__init__()
        self.conv1 = ConvBN(shapes, f"{name}.conv1", act=False)
        self.conv2 = ConvBN(shapes, f"{name}.conv2", act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.conv1(x) + self.conv2(x))


def upsample(x: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x, scale_factor=2, mode="nearest")


def max_pool(x: torch.Tensor, kernel: int, stride: int = 1) -> torch.Tensor:
    return F.max_pool2d(x, kernel, stride, kernel // 2)
