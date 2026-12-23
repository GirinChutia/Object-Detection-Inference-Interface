"""Torch-free ONNX Runtime execution stage."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..stages import ModelStage

_DEFAULT_PROVIDERS = (
    "CUDAExecutionProvider",
    "CoreMLExecutionProvider",
    "DmlExecutionProvider",
    "CPUExecutionProvider",
)


def _select_providers(ort: Any, providers: Sequence[str] | None) -> list[str]:
    if providers is not None:
        return list(providers)
    available = set(ort.get_available_providers())
    chosen = [p for p in _DEFAULT_PROVIDERS if p in available]
    return chosen or ["CPUExecutionProvider"]


class OnnxStage(ModelStage):
    """Execute an exported ONNX model via ``onnxruntime`` without importing ``torch``."""

    is_torch = False
    runtime_name = "onnx"

    def __init__(
        self,
        onnx_path: str | Path | None = None,
        *,
        providers: Sequence[str] | None = None,
        input_format: str | None = None,
        output_format: str | None = None,
        num_classes: int | None = None,
        session: Any = None,
    ) -> None:
        super().__init__(
            module=None,
            input_format=input_format,
            output_format=output_format,
            num_classes=num_classes,
            dtype="fp32",
        )
        #: rebuilds a CPU-only session if an auto-selected accelerator fails at run time
        self._cpu_fallback = None
        if session is not None:
            self.onnx_path = Path(onnx_path) if onnx_path is not None else None
            self.session = session
        else:
            if onnx_path is None:
                raise ValueError("OnnxStage requires either onnx_path or session.")
            path = Path(onnx_path)
            if not path.is_file():
                raise FileNotFoundError(f"ONNX model not found: {path}")
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise ImportError(
                    "OnnxStage requires onnxruntime; install with `pip install odii[onnx]`"
                ) from exc
            chosen = _select_providers(ort, providers)
            self.onnx_path = path
            if providers is None and chosen[0] != "CPUExecutionProvider":
                self._cpu_fallback = lambda: ort.InferenceSession(
                    str(path), providers=["CPUExecutionProvider"]
                )
            try:
                self.session = ort.InferenceSession(str(path), providers=chosen)
            except Exception as exc:
                if self._cpu_fallback is None:
                    raise
                # e.g. CoreML cannot compile the YOLOv9 graph
                warnings.warn(
                    f"{chosen[0]} could not load this model ({str(exc)[:200]}); using the CPU.",
                    stacklevel=2,
                )
                self.session, self._cpu_fallback = self._cpu_fallback(), None

        inputs = self.session.get_inputs()
        input_meta = inputs[0]
        self._input_name: str = input_meta.name
        input_type = getattr(input_meta, "type", "")
        self._input_dtype = np.float16 if input_type == "tensor(float16)" else np.float32
        self._output_names: list[str] = [o.name for o in self.session.get_outputs()]

    def to(self, device) -> OnnxStage:
        # ONNX Runtime execution providers are configured on session creation.
        return self

    def __call__(self, x: Any):
        arr = np.asarray(x, dtype=self._input_dtype)
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        feed = {self._input_name: arr}
        try:
            outputs = self.session.run(self._output_names, feed)
        except Exception as exc:
            if self._cpu_fallback is None:
                raise
            # e.g. CoreML cannot build an execution plan for the YOLOv4 graph
            warnings.warn(
                f"onnxruntime accelerator failed ({str(exc)[:200]}); falling back to "
                "CPUExecutionProvider",
                RuntimeWarning,
                stacklevel=2,
            )
            self.session, self._cpu_fallback = self._cpu_fallback(), None
            outputs = self.session.run(self._output_names, feed)
        if len(outputs) == 1:
            return outputs[0]
        return list(outputs)
