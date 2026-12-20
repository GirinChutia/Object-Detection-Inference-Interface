"""Stage base classes. A detector is Preprocessor -> ModelStage -> Postprocessor."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .detections import Detections


@dataclass
class PreprocessMeta:
    """What preprocessing did, so postprocessing can map boxes back to the original image."""

    orig_size: tuple[int, int]  # (height, width) of the original image
    input_size: tuple[int, int]  # (height, width) fed to the model
    ratio: tuple[float, float] = (1.0, 1.0)  # (rx, ry) scale original -> input
    pad: tuple[float, float] = (0.0, 0.0)  # (left, top) padding in input pixels
    extra: dict[str, Any] = field(default_factory=dict)


class Preprocessor:
    #: format tag of the produced tensor, e.g. "rgb_float01_nchw"; None = unchecked
    output_format: str | None = None

    def __call__(self, image: np.ndarray, device) -> tuple[Any, PreprocessMeta]:
        raise NotImplementedError


class ModelStage:
    input_format: str | None = None
    output_format: str | None = None
    num_classes: int | None = None

    def __init__(self, module=None, input_format=None, output_format=None, num_classes=None):
        self.module = module
        if input_format is not None:
            self.input_format = input_format
        if output_format is not None:
            self.output_format = output_format
        if num_classes is not None:
            self.num_classes = num_classes

    def to(self, device) -> ModelStage:
        if self.module is not None:
            self.module.to(device)
        return self

    def __call__(self, x):
        import torch

        if self.module is None:
            raise NotImplementedError
        self.module.eval()
        with torch.no_grad():
            return self.module(x)


class Postprocessor:
    input_format: str | None = None

    def __call__(self, raw, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        raise NotImplementedError


def check_compatible(upstream: str | None, downstream: str | None, up_name: str, down_name: str):
    """Raise if both tags are set and differ. Untagged stages skip the check."""
    if upstream is not None and downstream is not None and upstream != downstream:
        raise ValueError(
            f"{up_name} produces `{upstream}` but {down_name} expects `{downstream}`"
        )
