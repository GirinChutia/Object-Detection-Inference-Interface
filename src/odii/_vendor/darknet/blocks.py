"""Darknet layers.

Taken from LibreYOLO (https://github.com/LibreYOLO/libreyolo, commit 9950423b), reduced to
inference. MIT License. See LICENSE in this folder.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


DARKNET_BN_EPS = 1e-6


class DarknetBatchNorm2d(nn.Module):
    """Inference-exact Darknet batch normalization.

    Reproduces ``y = scales * (x - rolling_mean) / (sqrt(rolling_variance) +
    eps) + biases`` with ``eps = 1e-6`` added to the standard deviation. The
    parameter names mirror ``nn.BatchNorm2d`` (``weight`` = Darknet ``scales``,
    ``bias`` = Darknet ``biases``, ``running_mean`` = ``rolling_mean``,
    ``running_var`` = ``rolling_variance``) so converted checkpoints and the
    weight reader stay simple.

    This module is eval-oriented: it always normalizes with the running
    statistics. These families are inference/eval only in LibreYOLO v1, so no
    running-stat update path is implemented.
    """

    def __init__(self, num_features: int, eps: float = DARKNET_BN_EPS):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = self.running_mean.view(1, -1, 1, 1)
        var = self.running_var.view(1, -1, 1, 1)
        w = self.weight.view(1, -1, 1, 1)
        b = self.bias.view(1, -1, 1, 1)
        return (x - mean) / (torch.sqrt(var) + self.eps) * w + b

    def extra_repr(self) -> str:
        return f"{self.num_features}, eps={self.eps}"


class Mish(nn.Module):
    """Mish activation: ``x * tanh(softplus(x))`` (YOLOv4 backbone)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.tanh(F.softplus(x))


def make_activation(name: str) -> nn.Module:
    """Build an activation module from a Darknet ``activation=`` value."""
    if name == "leaky":
        return nn.LeakyReLU(0.1, inplace=True)
    if name == "mish":
        return Mish()
    if name in ("linear", "none"):
        return nn.Identity()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "logistic":
        return nn.Sigmoid()
    raise ValueError(f"Unsupported Darknet activation: {name!r}")


class DarknetConv(nn.Module):
    """``[convolutional]`` layer: Conv2d -> (Darknet)BN -> activation.

    With ``batch_normalize=1`` the convolution is bias-free and a
    :class:`DarknetBatchNorm2d` follows; otherwise the convolution carries its
    own bias and no norm is applied. Padding follows Darknet's ``pad=1``
    convention (``size // 2``).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        size: int,
        stride: int,
        batch_normalize: bool,
        activation: str,
        pad: bool = True,
    ):
        super().__init__()
        padding = (size // 2) if pad else 0
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=size,
            stride=stride,
            padding=padding,
            bias=not batch_normalize,
        )
        self.bn = DarknetBatchNorm2d(out_channels) if batch_normalize else None
        self.act = make_activation(activation)
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        return self.act(x)


class DarknetMaxPool(nn.Module):
    """``[maxpool]`` layer with Darknet's same-size stride-1 behaviour.

    For ``size=2, stride=1`` (used by yolov3-tiny / yolov4-tiny to keep spatial
    size), Darknet pads the right/bottom edges before pooling. We reproduce that
    with a ``-inf`` right/bottom pad. For the common ``size=2, stride=2`` case we
    pool with no padding, matching Darknet's downsample-by-two.
    """

    def __init__(self, size: int, stride: int):
        super().__init__()
        self.size = size
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride == 1 and self.size == 2:
            # Pad right/bottom before a same-size stride-1 max-pool. Use the
            # most-negative *finite* value rather than -inf: for max-pooling it
            # is numerically identical (no activation is smaller, and no window
            # here is all-padding), but -inf serializes to a literal some export
            # toolchains reject (e.g. ncnn/pnnx `5=-inf` in the .param).
            neg = torch.finfo(x.dtype).min
            x = F.pad(x, (0, 1, 0, 1), mode="constant", value=neg)
            return F.max_pool2d(x, kernel_size=2, stride=1)
        padding = (self.size - 1) // 2
        return F.max_pool2d(x, kernel_size=self.size, stride=self.stride, padding=padding)


class Upsample(nn.Module):
    """``[upsample]`` layer: nearest-neighbour upsampling by ``stride``."""

    def __init__(self, stride: int):
        super().__init__()
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, scale_factor=self.stride, mode="nearest")
