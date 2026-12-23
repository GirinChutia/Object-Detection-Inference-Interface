"""The YOLOv9 detection network (t, s, m, c), for inference.

Written for ODII from the architecture in the YOLOv9 paper (Wang and Liao, 2024).
Each block's kind and size come from the names and shapes in the weights file.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ._elan_layers import ConvBN, RepConv, max_pool, upsample

# Layer numbers in the weights file. The gaps are upsampling and concatenation.
LAYERS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 18, 19, 21, 22)
BINS = 16  # a box side is the mean of a distribution over this many distances


class Bottleneck(nn.Module):
    def __init__(self, shapes, name: str):
        super().__init__()
        self.conv1 = RepConv(shapes, f"{name}.conv1")
        self.conv2 = ConvBN(shapes, f"{name}.conv2")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.conv1(x))


class CSP(nn.Module):
    """Bottlenecks on one branch, a single convolution on the other."""

    def __init__(self, shapes, name: str):
        super().__init__()
        self.conv1 = ConvBN(shapes, f"{name}.conv1")
        self.conv2 = ConvBN(shapes, f"{name}.conv2")
        self.conv3 = ConvBN(shapes, f"{name}.conv3")
        count = 0
        while f"{name}.bottleneck.{count}.conv2.conv.weight" in shapes:
            count += 1
        self.bottleneck = nn.Sequential(
            *(Bottleneck(shapes, f"{name}.bottleneck.{i}") for i in range(count)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv3(torch.cat((self.bottleneck(self.conv1(x)), self.conv2(x)), 1))


class ELAN(nn.Module):
    """Split the first convolution in two, extend one half twice, merge all four parts.

    In the larger models each extension is a CSP block followed by a convolution.
    """

    def __init__(self, shapes, name: str):
        super().__init__()

        def branch(part: str):
            if f"{name}.{part}.conv.weight" in shapes:
                return ConvBN(shapes, f"{name}.{part}")
            return nn.Sequential(CSP(shapes, f"{name}.{part}.0"), ConvBN(shapes, f"{name}.{part}.1"))

        self.conv1 = ConvBN(shapes, f"{name}.conv1")
        self.conv2 = branch("conv2")
        self.conv3 = branch("conv3")
        self.conv4 = ConvBN(shapes, f"{name}.conv4")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        first, second = self.conv1(x).chunk(2, 1)
        third = self.conv2(second)
        return self.conv4(torch.cat((first, second, third, self.conv3(third)), 1))


class AverageDown(nn.Module):
    """Light smoothing, then a stride-2 convolution."""

    def __init__(self, shapes, name: str):
        super().__init__()
        self.conv = ConvBN(shapes, f"{name}.conv", stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.avg_pool2d(x, 2, 1))


class SplitDown(nn.Module):
    """Halve the size two ways: a stride-2 convolution on one half, max pooling on the other."""

    def __init__(self, shapes, name: str):
        super().__init__()
        self.conv1 = ConvBN(shapes, f"{name}.conv1", stride=2)
        self.conv2 = ConvBN(shapes, f"{name}.conv2")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        first, second = F.avg_pool2d(x, 2, 1).chunk(2, 1)
        return torch.cat((self.conv1(first), self.conv2(max_pool(second, 3, 2))), 1)


class PyramidPool(nn.Module):
    def __init__(self, shapes, name: str):
        super().__init__()
        self.conv1 = ConvBN(shapes, f"{name}.conv1")
        self.conv5 = ConvBN(shapes, f"{name}.conv5")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = [self.conv1(x)]
        for _ in range(3):
            parts.append(max_pool(parts[-1], 5))
        return self.conv5(torch.cat(parts, 1))


def _branch(shapes, name: str, groups: int) -> nn.Sequential:
    out_channels, in_channels = shapes[f"{name}.2.weight"][:2]
    return nn.Sequential(
        ConvBN(shapes, f"{name}.0"),
        ConvBN(shapes, f"{name}.1", groups=groups),
        nn.Conv2d(in_channels * groups, out_channels, 1, groups=groups),
    )


class Head(nn.Module):
    def __init__(self, shapes, name: str):
        super().__init__()
        self.anchor_conv = _branch(shapes, f"{name}.anchor_conv", groups=4)  # one per box side
        self.class_conv = _branch(shapes, f"{name}.class_conv", groups=1)


class Detect(nn.Module):
    def __init__(self, shapes, name: str):
        super().__init__()
        self.heads = nn.ModuleList(Head(shapes, f"{name}.heads.{i}") for i in range(3))

    def forward(self, features, images: torch.Tensor) -> torch.Tensor:
        """``(batch, boxes, 5 + classes)``: centre, size, objectness of 1, class scores."""
        rows = []
        for head, x in zip(self.heads, features):
            sides = head.anchor_conv(x)
            batch, _, height, width = sides.shape
            stride = images.shape[3] / width
            # cast after arange: ONNX Runtime has no half-precision Range
            bins = torch.arange(BINS, device=x.device).to(sides.dtype).view(1, 1, BINS, 1, 1)
            distance = (sides.view(batch, 4, BINS, height, width).softmax(2) * bins).sum(2)
            column = torch.arange(width, device=x.device).to(sides.dtype) + 0.5
            row = torch.arange(height, device=x.device).to(sides.dtype).view(-1, 1) + 0.5
            left, top, right, bottom = distance.unbind(1)
            centre_x = (column + (right - left) / 2) * stride
            centre_y = (row + (bottom - top) / 2) * stride
            box = torch.stack(
                (centre_x, centre_y, (left + right) * stride, (top + bottom) * stride), 1)
            scores = head.class_conv(x).sigmoid()
            out = torch.cat((box, torch.ones_like(scores[:, :1]), scores), 1)
            rows.append(out.flatten(2).transpose(1, 2))
        return torch.cat(rows, 1)


def _block(shapes, number: int) -> nn.Module:
    name = str(number)
    if number < 2:
        return ConvBN(shapes, name, stride=2)
    if number == 22:
        return Detect(shapes, name)
    if f"{name}.conv.conv.weight" in shapes:
        return AverageDown(shapes, name)
    if f"{name}.conv5.conv.weight" in shapes:
        return PyramidPool(shapes, name)
    if f"{name}.conv4.conv.weight" in shapes:
        return ELAN(shapes, name)
    return SplitDown(shapes, name)


class YOLOv9(nn.Module):
    def __init__(self, shapes):
        super().__init__()
        self.layers = nn.ModuleDict({str(n): _block(shapes, n) for n in LAYERS})

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        layer = self.layers
        x = layer["2"](layer["1"](layer["0"](images)))
        c3 = layer["4"](layer["3"](x))
        c4 = layer["6"](layer["5"](c3))
        c5 = layer["9"](layer["8"](layer["7"](c4)))
        p4 = layer["12"](torch.cat((upsample(c5), c4), 1))
        p3 = layer["15"](torch.cat((upsample(p4), c3), 1))
        n4 = layer["18"](torch.cat((layer["16"](p3), p4), 1))
        n5 = layer["21"](torch.cat((layer["19"](n4), c5), 1))
        return layer["22"]((p3, n4, n5), images)
