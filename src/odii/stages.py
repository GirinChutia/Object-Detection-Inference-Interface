"""Stage base classes. A detector is Preprocessor -> ModelStage -> Postprocessor."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .detections import Detections

_VALID_DTYPES = ("fp32", "fp16", "bf16")


@runtime_checkable
class Detector(Protocol):
    """Structural protocol implemented by Pipeline and any compatible detector."""

    def __call__(self, source: Any, conf: float = ..., iou: float = ...) -> Any: ...


@dataclass
class PreprocessMeta:
    """What preprocessing did, so postprocessing can map boxes back to the original image."""

    orig_size: tuple[int, int]  # (height, width) of the original image
    input_size: tuple[int, int]  # (height, width) fed to the model
    ratio: tuple[float, float] = (1.0, 1.0)  # (rx, ry) scale original -> input
    pad: tuple[float, float] = (0.0, 0.0)  # (left, top) padding in input pixels
    roi_offset: tuple[float, float] = (0.0, 0.0)  # (x0, y0) offset when cropping an ROI
    extra: dict[str, Any] = field(default_factory=dict)


class Preprocessor:
    #: format tag of the produced tensor, e.g. "rgb_float01_nchw"; None = unchecked
    output_format: str | None = None

    def __call__(self, image: np.ndarray, device) -> tuple[Any, PreprocessMeta]:
        raise NotImplementedError

    def pre_batch(self, images, device=None) -> tuple[Any, list[PreprocessMeta]]:
        xs, metas = [], []
        for image in images:
            x, meta = self(image, device)
            xs.append(x)
            metas.append(meta)
        if not xs:
            return xs, metas
        first = xs[0]
        if isinstance(first, np.ndarray):
            return np.concatenate(xs, axis=0), metas
        torch = sys.modules.get("torch")
        if torch is not None and isinstance(first, torch.Tensor):
            return torch.cat(xs, dim=0), metas
        return xs, metas


def _amp_dtype(torch, dtype: str):
    if dtype == "fp16":
        return torch.float16
    if dtype == "bf16":
        return torch.bfloat16
    return None


def _validate_autocast(torch, device_type: str, dtype: str):
    amp_dtype = _amp_dtype(torch, dtype)
    if amp_dtype is None:
        return None
    if not hasattr(torch, "autocast"):
        raise ValueError(
            f"dtype={dtype!r} requires torch.autocast, which is unavailable in torch {torch.__version__}"
        )
    try:
        ctx = torch.autocast(device_type=device_type, dtype=amp_dtype)
    except (RuntimeError, ValueError, TypeError) as e:
        raise ValueError(
            f"dtype={dtype!r} autocast is not supported on device {device_type!r} "
            f"with torch {torch.__version__}: {e}"
        ) from e
    # Ensure backend actually supports autocast on this device_type
    amp_mod = getattr(torch, "amp", None)
    ac_mod = getattr(amp_mod, "autocast_mode", None) if amp_mod is not None else None
    is_avail = getattr(ac_mod, "is_autocast_available", None) if ac_mod is not None else None
    if is_avail is not None and not is_avail(device_type):
        raise ValueError(
            f"dtype={dtype!r} autocast is not available on device {device_type!r} "
            f"with torch {torch.__version__}"
        )
    return ctx


class ModelStage:
    input_format: str | None = None
    output_format: str | None = None
    num_classes: int | None = None
    is_torch: bool = True

    def __init__(
        self,
        module=None,
        input_format=None,
        output_format=None,
        num_classes=None,
        dtype: str = "fp32",
    ):
        if dtype not in _VALID_DTYPES:
            raise ValueError(
                f"Unsupported dtype {dtype!r}; expected one of {_VALID_DTYPES}"
            )
        self.module = module
        self.dtype = dtype
        self._device = None
        if input_format is not None:
            self.input_format = input_format
        if output_format is not None:
            self.output_format = output_format
        if num_classes is not None:
            self.num_classes = num_classes

    def to(self, device) -> ModelStage:
        import torch

        dev = torch.device(device)
        if self.dtype != "fp32":
            _validate_autocast(torch, dev.type, self.dtype)
        if self.module is not None:
            self.module.to(dev)
            self.module.eval()
        self._device = dev
        return self

    def __call__(self, x):
        import torch

        if self.module is None:
            raise NotImplementedError
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
            if self._device is not None:
                x = x.to(self._device)
        elif isinstance(x, torch.Tensor) and self._device is not None and x.device != self._device:
            x = x.to(self._device)
        with torch.inference_mode():
            if self.dtype != "fp32":
                dev_type = self._device.type if self._device is not None else x.device.type
                amp_dtype = _amp_dtype(torch, self.dtype)
                with torch.autocast(device_type=dev_type, dtype=amp_dtype):
                    return self.module(x)
            return self.module(x)


def _slice_batch_item(raw, i: int, _top: bool = True):
    """Image ``i`` of a batched model output, shaped like the output for a batch of one."""
    if _top and isinstance(raw, (list, tuple)) and raw and all(isinstance(r, dict) for r in raw):
        return type(raw)([raw[i]])  # one dict per image (torchvision detectors)
    if isinstance(raw, dict):  # one dict of batched arrays (DETR-style)
        items = {k: _slice_batch_item(v, i, False) for k, v in raw.items()}
        return items if type(raw) is dict else type(raw)(**items)
    if isinstance(raw, list):
        return [_slice_batch_item(item, i, False) for item in raw]
    if isinstance(raw, tuple):
        return tuple(_slice_batch_item(item, i, False) for item in raw)
    if raw is None:
        return None
    return raw[i : i + 1]


class Postprocessor:
    input_format: str | None = None

    def __call__(self, raw, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        raise NotImplementedError

    def post_batch(self, raw, metas: list[PreprocessMeta], conf: float, iou: float) -> list[Detections]:
        return [self(_slice_batch_item(raw, i), meta, conf, iou) for i, meta in enumerate(metas)]


def check_compatible(upstream: str | None, downstream: str | None, up_name: str, down_name: str):
    """Raise if both tags are set and differ. Untagged stages skip the check."""
    if upstream is not None and downstream is not None and upstream != downstream:
        raise ValueError(
            f"{up_name} produces `{upstream}` but {down_name} expects `{downstream}`"
        )
