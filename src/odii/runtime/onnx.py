"""Torch-free ONNX Runtime execution stage."""

from __future__ import annotations

import hashlib
import os
import re
import threading
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..stages import ModelStage
from ..weights import file_sha256

_DEFAULT_PROVIDERS = (
    "CUDAExecutionProvider",
    "CoreMLExecutionProvider",
    "DmlExecutionProvider",
    "CPUExecutionProvider",
)

#: the batch-override and CoreML options used here need onnxruntime 1.20 or newer
_COREML_MIN_ORT = (1, 20)


def _select_providers(ort: Any, providers: Sequence[str] | None) -> list[str]:
    if providers is not None:
        return list(providers)
    available = set(ort.get_available_providers())
    chosen = [p for p in _DEFAULT_PROVIDERS if p in available]
    return chosen or ["CPUExecutionProvider"]


def coreml_available(ort: Any) -> bool:
    """True when CoreML is usable through this onnxruntime build (version 1.20 or newer)."""
    numbers = [int(n) for n in re.findall(r"\d+", str(getattr(ort, "__version__", "0")))[:2]]
    if tuple(numbers) < _COREML_MIN_ORT:
        return False
    return "CoreMLExecutionProvider" in ort.get_available_providers()


def _coreml_cache_dir(onnx_path: Path, ort_version: str, model_format: str) -> Path | None:
    """Compiled-model cache for one model file, or None when it cannot be created.

    onnxruntime does not notice when the ONNX file changes, so the key hashes the file
    contents together with the onnxruntime version and the CoreML format.
    """
    root = os.environ.get("ODII_CACHE_DIR") or None
    base = Path(root) if root else Path.home() / ".cache" / "odii"
    token = f"{file_sha256(onnx_path)}\0{ort_version}\0{model_format}"
    key = hashlib.sha256(token.encode("utf-8")).hexdigest()
    target = base / "coreml" / key
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    return target


class OnnxStage(ModelStage):
    """Execute an exported ONNX model via ``onnxruntime`` without importing ``torch``.

    With ``coreml_format`` set and CoreML in use, the dynamic ``batch`` dimension is fixed to
    1 at session load and batches run one image at a time, because CoreML handles a dynamic
    batch badly. The outputs are concatenated again, so callers see the same shapes.
    """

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
        coreml_format: str | None = None,
        coreml_cache: bool = True,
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
        self._fallback_lock = threading.Lock()
        #: True while CoreML runs the model one image at a time
        self._split_batch = False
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
                    "OnnxStage requires onnxruntime; install with `pip install pyodii[onnx]`"
                ) from exc
            chosen = _select_providers(ort, providers)
            self.onnx_path = path
            if providers is None and chosen[0] != "CPUExecutionProvider":
                self._cpu_fallback = lambda: ort.InferenceSession(
                    str(path), providers=["CPUExecutionProvider"]
                )
            # a plain "CoreMLExecutionProvider" string only; a (name, options) tuple is kept as given
            use_coreml = (
                coreml_format is not None
                and coreml_available(ort)
                and "CoreMLExecutionProvider" in chosen
            )
            try:
                if use_coreml:
                    self.session = self._coreml_session(ort, path, chosen, coreml_format, coreml_cache)
                    self._split_batch = True
                else:
                    self.session = ort.InferenceSession(str(path), providers=chosen)
            except Exception as exc:
                if self._cpu_fallback is None:
                    raise
                # e.g. CoreML cannot compile the YOLOv9 graph
                warnings.warn(
                    f"{chosen[0]} could not load this model ({str(exc)[:200]}); using the CPU.",
                    stacklevel=2,
                )
                self._use_cpu()

        inputs = self.session.get_inputs()
        input_meta = inputs[0]
        self._input_name: str = input_meta.name
        input_type = getattr(input_meta, "type", "")
        self._input_dtype = np.float16 if input_type == "tensor(float16)" else np.float32
        self._output_names: list[str] = [o.name for o in self.session.get_outputs()]

    @staticmethod
    def _coreml_session(
        ort: Any, path: Path, chosen: list[str], model_format: str, use_cache: bool
    ) -> Any:
        options: dict[str, str] = {"ModelFormat": model_format}
        # only MLProgram is cached: its entries are small and save seconds, while a
        # NeuralNetwork entry can reach hundreds of megabytes to save about two
        if use_cache and model_format == "MLProgram":
            cache = _coreml_cache_dir(path, str(ort.__version__), model_format)
            if cache is not None:
                options["ModelCacheDirectory"] = str(cache)
        sess_options = ort.SessionOptions()
        sess_options.add_free_dimension_override_by_name("batch", 1)
        providers = [
            ("CoreMLExecutionProvider", options) if p == "CoreMLExecutionProvider" else p
            for p in chosen
        ]
        return ort.InferenceSession(str(path), sess_options=sess_options, providers=providers)

    def _use_cpu(self) -> bool:
        with self._fallback_lock:
            if self._cpu_fallback is None:
                return False
            self.session, self._cpu_fallback = self._cpu_fallback(), None
            self._split_batch = False
            return True

    def to(self, device) -> OnnxStage:
        # ONNX Runtime execution providers are configured on session creation.
        return self

    def _run(self, arr: np.ndarray) -> list[np.ndarray]:
        if not self._split_batch or arr.shape[0] <= 1:
            return self.session.run(self._output_names, {self._input_name: arr})
        parts = [
            self.session.run(
                self._output_names,
                {self._input_name: np.ascontiguousarray(arr[i : i + 1])},
            )
            for i in range(arr.shape[0])
        ]
        return [
            np.concatenate([part[k] for part in parts], axis=0)
            for k in range(len(self._output_names))
        ]

    def _checked_run(self, arr: np.ndarray) -> list[np.ndarray]:
        """A NaN score passes no threshold, so it would read as "nothing found"."""
        outputs = self._run(arr)
        if any(o.dtype.kind == "f" and np.isnan(o).any() for o in outputs):
            raise RuntimeError(
                "The model returned NaN, so its detections can't be trusted. The weights may "
                "be damaged, or half precision or the accelerator may be at fault."
            )
        return outputs

    def __call__(self, x: Any):
        arr = np.asarray(x, dtype=self._input_dtype)
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        failed_session = self.session
        try:
            outputs = self._checked_run(arr)
        except Exception as exc:
            if self._cpu_fallback is None and self.session is failed_session:
                raise
            # e.g. CoreML cannot build an execution plan for the YOLOv4 graph
            if self._use_cpu():
                warnings.warn(
                    f"onnxruntime accelerator failed ({str(exc)[:200]}); falling back to "
                    "CPUExecutionProvider",
                    RuntimeWarning,
                    stacklevel=2,
                )
            outputs = self._checked_run(arr)
        if len(outputs) == 1:
            return outputs[0]
        return list(outputs)
