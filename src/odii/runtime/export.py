"""Self-contained ODII ONNX bundle export with zero-drift checks."""

from __future__ import annotations

import copy
import inspect
import os
import shutil
import uuid
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..eval.diff import diff
from ..models.detr import INPUT_FORMAT as DETR_FORMAT
from ..models.fasterrcnn import INPUT_FORMAT as FASTERRCNN_FORMAT
from ..pipeline import Pipeline
from ..pre.hooks import ROICrop
from ..weights import file_sha256
from ._detr_export import export_patches
from .bundle import (
    MANIFEST_NAME,
    load_bundle,
    serialize_pipeline_manifest,
    write_manifest,
)

# output_format -> names of the two outputs kept as a pair
_PAIR_OUTPUTS = {
    "darknet_boxes_confs": ("boxes", "confs"),
    DETR_FORMAT: ("logits", "boxes"),
    FASTERRCNN_FORMAT: ("scores", "boxes"),
}


def _clone_fixed_size_pre(pre: Any) -> Any:
    cloned = copy.copy(pre)
    cloned.fixed_size = True
    return cloned


def _input_hw(pre: Any) -> tuple[int, int]:
    if hasattr(pre, "height") and hasattr(pre, "width"):
        return int(pre.height), int(pre.width)
    size = getattr(pre, "size", 640)
    if isinstance(size, (tuple, list)):
        return int(size[0]), int(size[1])
    s = int(size)
    return s, s


def _trace_input(pipeline: Pipeline, dtype: Any) -> Any:
    import torch

    h, w = _input_hw(pipeline.pre)
    if not _is_fasterrcnn(pipeline):
        return torch.zeros((1, 3, h, w), dtype=dtype)
    # the network reads each image's size from its zero padding, so zeros would be an empty image
    stride = pipeline.pre.stride
    shape = (1, 3, -(-h // stride) * stride, -(-w // stride) * stride)
    noise = np.random.default_rng(0).standard_normal(shape, dtype=np.float32)
    return torch.from_numpy(noise).to(dtype)


def _dynamic_axes(pipeline: Pipeline, output_names: list[str], dynamic_batch: bool):
    axes: dict[str, dict[int, str]] = {}
    if dynamic_batch:
        axes = {name: {0: "batch"} for name in ("images", *output_names)}
    if _is_fasterrcnn(pipeline):
        # any padded size goes in, and a small one can give fewer proposals
        axes.setdefault("images", {}).update({2: "height", 3: "width"})
        for name in output_names:
            axes.setdefault(name, {})[1] = "proposals"
    return axes or None


def _default_verify_images(pipeline: Pipeline) -> list[np.ndarray]:
    h, w = _input_hw(pipeline.pre)
    # ROI crops run on the raw frame before letterboxing, so the image must reach each ROI's far edge
    for hook in pipeline.pre_hooks.hooks:
        if isinstance(hook, ROICrop):
            _, _, x1, y1 = hook.xyxy
            w = max(w, x1)
            h = max(h, y1)
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    return [img]


def _verify_batch(torch_pipe: Pipeline, onnx_pipe: Pipeline, images: Sequence[Any]) -> None:
    """Final boxes of one ONNX batch against one-image-at-a-time PyTorch results.

    Raw query order can differ inside a batch, so only the detections are compared. With a
    single verify image, the batch is the image, its horizontal flip and its vertical flip.
    """
    import cv2

    from ..eval.diff import DiffReport, compare_detections

    arrays = []
    for img in images:
        arrays.append(cv2.imread(os.fspath(img)) if isinstance(img, (str, os.PathLike))
                      else np.asarray(img))
    if len(arrays) == 1:
        first = arrays[0]
        arrays = [first, np.ascontiguousarray(first[:, ::-1]), np.ascontiguousarray(first[::-1])]
    # near-zero scores are noise: their boxes can move without mattering
    singles = [torch_pipe(img, conf=0.05) for img in arrays]
    batched = onnx_pipe(arrays, conf=0.05)
    cmps = [compare_detections(a, b) for a, b in zip(singles, batched)]
    matched = sum(c["matched"] for c in cmps)
    report = DiffReport(
        images=[],
        total_matched=matched,
        total_only_baseline=sum(c["only_baseline"] for c in cmps),
        total_only_candidate=sum(c["only_candidate"] for c in cmps),
        mean_iou=(sum(c["mean_iou"] * c["matched"] for c in cmps) / matched) if matched else 1.0,
        mean_score_delta=(
            sum(c["mean_score_delta"] * c["matched"] for c in cmps) / matched if matched else 0.0
        ),
        mean_baseline_ms=0.0,
        mean_candidate_ms=0.0,
    )
    try:
        report.assert_no_regression()
    except AssertionError as exc:
        raise AssertionError(f"batched ONNX check failed (batch of {len(arrays)}): {exc}") from None


def _is_detr(pipeline: Pipeline) -> bool:
    return getattr(pipeline.model, "output_format", None) == DETR_FORMAT


def _is_fasterrcnn(pipeline: Pipeline) -> bool:
    return getattr(pipeline.model, "output_format", None) == FASTERRCNN_FORMAT


def _hf_model_type(pipeline: Pipeline) -> str | None:
    """The transformers model type of an RF-DETR or D-FINE pipeline, else None."""
    module = getattr(pipeline.model, "module", None)
    return getattr(getattr(getattr(module, "hf", None), "config", None), "model_type", None)


def _make_unwrap_output(inner: Any, output_format: str) -> Any:
    from torch import nn

    preserve_pair = output_format in _PAIR_OUTPUTS

    class _UnwrapOutput(nn.Module):
        def __init__(self, module: nn.Module) -> None:
            super().__init__()
            self.inner = module

        def forward(self, x):
            out = self.inner(x)
            if isinstance(out, (tuple, list)):
                if preserve_pair:
                    return (out[0], out[1])
                return out[0]
            return out

    return _UnwrapOutput(inner)


def _cpu_copy(module: Any) -> Any:
    """Deep copy on the CPU, including tensors cached as plain attributes.

    ``.cpu()`` only moves parameters and buffers; some heads keep their grids
    (and strides) as ordinary attributes, which stay on MPS/CUDA after a run there.
    """
    import torch

    clone = copy.deepcopy(module).cpu().eval()
    for m in clone.modules():
        for name, value in list(vars(m).items()):
            if name.startswith("_"):
                continue
            if isinstance(value, torch.Tensor):
                setattr(m, name, torch.zeros(1) if name == "grid" else value.cpu())
            elif isinstance(value, list) and value and all(
                isinstance(v, torch.Tensor) for v in value
            ):
                setattr(
                    m,
                    name,
                    [torch.zeros(1) for _ in value] if name == "grid" else [v.cpu() for v in value],
                )
    return clone


def _default_onnx_export(
    pipeline: Pipeline,
    onnx_path: Path,
    *,
    opset: int,
    dynamic_batch: bool,
    half: bool,
) -> None:
    if not getattr(pipeline.model, "is_torch", False):
        raise ValueError(
            "odii.export() requires a PyTorch-backed pipeline to export model.onnx. A model "
            "that is already ONNX, or a bundle, can be used as it is with predict or serve."
        )
    try:
        import onnx  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "odii.export() requires onnx; install with `pip install pyodii[export]`"
        ) from exc

    import torch

    inner = pipeline.model.module
    if inner is None:
        raise ValueError("odii.export() requires pipeline.model.module to be set.")

    output_format = getattr(pipeline.model, "output_format", "")
    wrapped = _make_unwrap_output(_cpu_copy(inner), output_format)
    dtype = torch.float16 if half else torch.float32
    if half:
        wrapped = wrapped.half()

    dummy = _trace_input(pipeline, dtype)
    output_names = list(_PAIR_OUTPUTS.get(output_format, ("output",)))
    dynamic_axes = _dynamic_axes(pipeline, output_names, dynamic_batch)

    # torch>=2.9 defaults to the dynamo exporter, which needs onnxscript and ignores
    # dynamic_axes; keep the TorchScript exporter this function is written for.
    legacy_kwargs = (
        {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    )
    with (
        warnings.catch_warnings(),
        export_patches(_hf_model_type(pipeline), wrapped, tuple(dummy.shape[2:])),
    ):
        if _is_fasterrcnn(pipeline):
            # what the trace fixes, such as the feature map scales, is the same for every size
            warnings.simplefilter("ignore", torch.jit.TracerWarning)
        torch.onnx.export(
            wrapped,
            dummy,
            str(onnx_path),
            opset_version=opset,
            input_names=["images"],
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            **legacy_kwargs,
        )


def export(
    pipeline: Pipeline,
    out_dir: str | Path,
    *,
    opset: int = 17,
    dynamic_batch: bool = True,
    half: bool = False,
    verify: bool = True,
    force_fixed_size: bool = False,
    allow_partial: bool = False,
    verify_images: Sequence[Any] | None = None,
    model_name: str | None = None,
    _onnx_exporter: Callable[..., Any] | None = None,
    _verify_session: Any = None,
) -> Path:
    """Export a PyTorch ODII :class:`Pipeline` to a self-contained ONNX bundle directory."""
    if opset < 11:
        raise ValueError(f"opset must be 11 or higher, got {opset}")
    if half and _hf_model_type(pipeline) == "d_fine":
        raise ValueError(
            "FP16 export (half=True) is not supported for D-FINE: PyTorch can crash while "
            "tracing it in half precision. Export with half=False."
        )
    if half and _is_fasterrcnn(pipeline):
        raise ValueError(
            "FP16 export (half=True) is not supported for Faster R-CNN. Export with half=False."
        )
    # Faster R-CNN's graph takes any height and width, so its variable-size input is exported as is
    if getattr(pipeline.pre, "fixed_size", True) is False and not _is_fasterrcnn(pipeline):
        if not force_fixed_size:
            raise ValueError(
                "Cannot export a variable-size (fixed_size=False) pipeline without drift risk. "
                "Reload with fixed_size=True to validate first, or pass force_fixed_size=True."
            )
        warnings.warn(
            "Forcing fixed_size=True for ONNX export; results may differ slightly "
            "from variable-size (fixed_size=False) inference.",
            UserWarning,
            stacklevel=2,
        )
        export_pipe = copy.copy(pipeline)
        export_pipe._pre = _clone_fixed_size_pre(pipeline.pre)
    else:
        export_pipe = pipeline

    # Fail fast before writing files or running ONNX export.
    manifest = serialize_pipeline_manifest(
        export_pipe,
        model_name=model_name,
        onnx_filename="model.onnx",
        source_weights_sha256=getattr(pipeline, "weights_sha256", None),
        allow_partial=allow_partial,
    )

    target_dir = Path(out_dir)
    if target_dir.exists() and not target_dir.is_dir():
        raise ValueError(f"Export target is not a directory: {target_dir}")

    # build and verify elsewhere, so a failure can't leave (or damage) a bundle
    staging = _make_staging(target_dir)
    try:
        onnx_path = staging / "model.onnx"
        exporter = _onnx_exporter if _onnx_exporter is not None else _default_onnx_export
        try:
            exporter(
                export_pipe,
                onnx_path,
                opset=opset,
                dynamic_batch=dynamic_batch,
                half=half,
            )
        except Exception as exc:
            if opset == 17:
                raise
            reason = (str(exc).splitlines() or [type(exc).__name__])[0]
            raise ValueError(
                f"PyTorch couldn't export this model with opset {opset} ({reason}). "
                "Use the default, 17."
            ) from exc
        manifest["onnx_sha256"] = file_sha256(onnx_path)
        write_manifest(manifest, staging)

        if verify:
            # the staging copy is thrown away, so don't keep a compiled CoreML model of it
            onnx_pipe = load_bundle(staging, _session=_verify_session, _coreml_cache=False)
            imgs = (
                list(verify_images)
                if verify_images is not None
                else _default_verify_images(export_pipe)
            )
            report = diff(export_pipe, onnx_pipe, imgs)
            report.assert_no_regression()
            del onnx_pipe  # release the model file before moving it
            if dynamic_batch and (_is_detr(export_pipe) or _is_fasterrcnn(export_pipe)):
                # CoreML runs batches one image at a time, so check the batched graph on the CPU
                cpu_pipe = load_bundle(
                    staging, providers=["CPUExecutionProvider"], _session=_verify_session
                )
                _verify_batch(export_pipe, cpu_pipe, imgs)
                del cpu_pipe
            if not (
                report.total_matched
                or report.total_only_baseline
                or report.total_only_candidate
            ):
                warnings.warn(
                    "ONNX parity check is inconclusive: the verification images produced no "
                    "detections. Pass verify_images= (CLI: --verify-image) with real examples.",
                    UserWarning,
                    stacklevel=2,
                )
        _promote(staging, target_dir)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    return target_dir


def _make_staging(target: Path) -> Path:
    """A new empty directory next to ``target`` (inside it if the parent can't be used)."""
    resolved = target.resolve()
    name = f".{resolved.name}.tmp-{uuid.uuid4().hex[:8]}"
    resolved.parent.mkdir(parents=True, exist_ok=True)
    if not resolved.is_mount():  # a rename can't cross into a mounted directory
        try:
            staging = resolved.parent / name
            staging.mkdir()
            return staging
        except PermissionError:
            pass
    resolved.mkdir(exist_ok=True)
    staging = resolved / name
    staging.mkdir()
    return staging


def _promote(staging: Path, target: Path) -> None:
    """Move the finished bundle into ``target``, keeping any other files already there.

    Files being replaced are set aside first and put back if a move fails.
    """
    if not target.exists():
        os.replace(staging, target)
        return
    backup = staging / ".previous"
    backup.mkdir()
    moved: list[str] = []
    # manifest last: it is what makes the directory loadable
    names = sorted(
        (p.name for p in staging.iterdir() if p.name != backup.name),
        key=lambda n: (n == MANIFEST_NAME, n),
    )
    try:
        for name in names:
            if (target / name).exists():
                os.replace(target / name, backup / name)
            moved.append(name)
            os.replace(staging / name, target / name)
    except BaseException:
        for name in moved:
            if (backup / name).exists():
                os.replace(backup / name, target / name)
            else:
                (target / name).unlink(missing_ok=True)
        raise
