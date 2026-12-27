"""The YOLOv7 detection network, for inference.

Written for ODII from the architecture in the YOLOv7 paper (Wang, Bochkovskiy and
Liao, 2022). Layers are numbered as in the weights file; the numbers that are
missing there are pooling, upsampling and concatenation, which hold no weights.
"""

from __future__ import annotations

import torch
from torch import nn

from ._elan_layers import ConvBN, RepConv, max_pool, upsample

ANCHORS = (  # (width, height) in input pixels, for strides 8, 16 and 32
    ((12, 16), (19, 36), (40, 28)),
    ((36, 75), (76, 55), (72, 146)),
    ((142, 110), (192, 243), (459, 401)),
)
_STRIDE_TWO = {1, 3, 15, 28, 41, 79, 92}
_PLAIN = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 14, 15, 17, 18, 19, 20, 21, 22, 24, 26, 27, 28,
    30, 31, 32, 33, 34, 35, 37, 39, 40, 41, 43, 44, 45, 46, 47, 48, 50, 52, 54, 56, 57, 58,
    59, 60, 61, 63, 64, 66, 68, 69, 70, 71, 72, 73, 75, 77, 78, 79, 81, 82, 83, 84, 85, 86,
    88, 90, 91, 92, 94, 95, 96, 97, 98, 99, 101,
]


class SPPCSPC(nn.Module):
    """Spatial pyramid pooling on one branch, a single convolution on the other."""

    def __init__(self, shapes, name: str):
        super().__init__()
        self.pre_conv = nn.Sequential(*(ConvBN(shapes, f"{name}.pre_conv.{i}") for i in range(3)))
        self.short_conv = ConvBN(shapes, f"{name}.short_conv")
        self.post_conv = nn.Sequential(*(ConvBN(shapes, f"{name}.post_conv.{i}") for i in range(2)))
        self.merge_conv = ConvBN(shapes, f"{name}.merge_conv")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pre_conv(x)
        pooled = torch.cat([y] + [max_pool(y, k) for k in (5, 9, 13)], 1)
        return self.merge_conv(torch.cat((self.post_conv(pooled), self.short_conv(x)), 1))


class Offset(nn.Module):
    """A learned value per channel, added or multiplied."""

    def __init__(self, shape):
        super().__init__()
        self.implicit = nn.Parameter(torch.empty(shape))


class Head(nn.Module):
    def __init__(self, shapes, name: str):
        super().__init__()
        out_channels, in_channels = shapes[f"{name}.head_conv.weight"][:2]
        self.head_conv = nn.Conv2d(in_channels, out_channels, 1)
        self.implicit_a = Offset(shapes[f"{name}.implicit_a.implicit"])
        self.implicit_m = Offset(shapes[f"{name}.implicit_m.implicit"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head_conv(x + self.implicit_a.implicit) * self.implicit_m.implicit


class Detect(nn.Module):
    def __init__(self, shapes, name: str):
        super().__init__()
        self.heads = nn.ModuleList(Head(shapes, f"{name}.heads.{i}") for i in range(3))


class YOLOv7(nn.Module):
    """Returns the three raw head maps, smallest stride first."""

    def __init__(self, shapes):
        super().__init__()
        layers = {str(i): ConvBN(shapes, str(i), 2 if i in _STRIDE_TWO else 1) for i in _PLAIN}
        layers["51"] = SPPCSPC(shapes, "51")
        layers.update({str(i): RepConv(shapes, str(i)) for i in (102, 103, 104)})
        layers["105"] = Detect(shapes, "105")
        self.layers = nn.ModuleDict(layers)

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        def run(x, *numbers):
            for n in numbers:
                x = self.layers[str(n)](x)
            return x

        def elan(x, first, second, chain, merge, keep_every):
            """Two 1x1 branches and a chain of 3x3 layers, concatenated and merged."""
            outputs = [run(x, first), run(x, second)]
            for n in chain:
                outputs.append(run(outputs[-1], n))
            kept = outputs[::-1][::keep_every]
            if keep_every > 1:
                kept.append(outputs[0])
            return run(torch.cat(kept, 1), merge)

        def shrink(x, after_pool, before_conv, conv, *extra):
            """Halve the size by both max pooling and a stride-2 convolution."""
            pooled = run(max_pool_half(x), after_pool)
            return torch.cat((run(x, before_conv, conv), pooled, *extra), 1)

        def max_pool_half(x):
            return nn.functional.max_pool2d(x, 2, 2)

        # backbone
        x = run(images, 0, 1, 2, 3)
        x = elan(x, 4, 5, (6, 7, 8, 9), 11, keep_every=2)
        x = shrink(x, 13, 14, 15)
        c3 = elan(x, 17, 18, (19, 20, 21, 22), 24, keep_every=2)
        x = shrink(c3, 26, 27, 28)
        c4 = elan(x, 30, 31, (32, 33, 34, 35), 37, keep_every=2)
        x = shrink(c4, 39, 40, 41)
        x = elan(x, 43, 44, (45, 46, 47, 48), 50, keep_every=2)
        # top-down path
        p5 = run(x, 51)
        x = torch.cat((run(c4, 54), upsample(run(p5, 52))), 1)
        p4 = elan(x, 56, 57, (58, 59, 60, 61), 63, keep_every=1)
        x = torch.cat((run(c3, 66), upsample(run(p4, 64))), 1)
        p3 = elan(x, 68, 69, (70, 71, 72, 73), 75, keep_every=1)
        # bottom-up path
        x = shrink(p3, 77, 78, 79, p4)
        n4 = elan(x, 81, 82, (83, 84, 85, 86), 88, keep_every=1)
        x = shrink(n4, 90, 91, 92, p5)
        n5 = elan(x, 94, 95, (96, 97, 98, 99), 101, keep_every=1)

        heads = self.layers["105"].heads
        return [heads[0](run(p3, 102)), heads[1](run(n4, 103)), heads[2](run(n5, 104))]
