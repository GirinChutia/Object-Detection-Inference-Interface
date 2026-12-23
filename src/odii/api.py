from __future__ import annotations

from pathlib import Path

from . import registry
from . import weights as _weights
from .registry import register


def load(
    name: str | Path,
    weights=None,
    device: str = "auto",
    class_names=None,
    dtype: str | None = None,
    fixed_size: bool | None = None,
    pre_hooks=None,
    quality_gate=None,
    classes=None,
    exclude_classes=None,
    post_filters=None,
    provenance: bool = False,
    providers=None,
    trust: bool = False,
    _session=None,
    **kwargs,
):
    """Build a Pipeline for a registered model, a YOLO-style ``.onnx`` file, or an ODII bundle.

    Checkpoints load in PyTorch's safe mode. YOLOv6 and YOLOv7 files are pickled
    models, so they need ``trust=True``, which lets the file run code. Use it only for
    files whose source you trust. Bundles ignore ``trust``.
    """
    bundle_path = Path(name)
    # bundles carry their own weights, so weights= means the model, even next to a same-named folder
    if weights is None and (bundle_path / "odii.json").is_file():
        from .runtime.bundle import load_bundle

        pipeline = load_bundle(
            bundle_path,
            providers=providers,
            provenance=provenance,
            _session=_session,
        )
        if pre_hooks is not None:
            pipeline.pre_hooks = pre_hooks
        if quality_gate is not None:
            pipeline.quality_gate = quality_gate
        if classes is not None:
            pipeline.classes = list(classes)
        if exclude_classes is not None:
            pipeline.exclude_classes = list(exclude_classes)
        if post_filters is not None:
            pipeline.post_filters = tuple(post_filters)
        return pipeline

    model_name = name
    onnx_file = (
        weights is None and bundle_path.suffix.lower() == ".onnx" and bundle_path.is_file()
    )
    if onnx_file:
        from .models.yolo_onnx import load_yolo_onnx

        if dtype is not None or fixed_size is not None or trust:
            raise ValueError("dtype, fixed_size and trust don't apply to an .onnx file.")
        pipeline = load_yolo_onnx(
            bundle_path, device=device, class_names=class_names, providers=providers,
            _session=_session, **kwargs,
        )
        weights, model_name = bundle_path, bundle_path.stem
    else:
        entry = registry.resolve(name)
        if dtype is not None:
            kwargs["dtype"] = dtype
        if fixed_size is not None:
            kwargs["fixed_size"] = fixed_size
        if trust:  # passed only when set, so factories without a `trust` parameter still work
            kwargs["trust"] = True
        try:
            pipeline = entry.factory(
                weights=weights,
                device=device,
                class_names=class_names,
                **kwargs,
            )
        except ModuleNotFoundError as exc:
            root = (exc.name or "").split(".")[0]
            if root == "transformers":
                raise ImportError(
                    f"{name!r} needs transformers; install it with `pip install \"odii[detr]\"`"
                ) from exc
            if root not in ("torch", "torchvision"):
                raise
            raise ImportError(
                f"{name!r} needs PyTorch; install it with `pip install \"odii[torch]\"` "
                "(exported ONNX bundles only need `odii[onnx]`)"
            ) from exc
    if pre_hooks is not None:
        pipeline.pre_hooks = pre_hooks
    if quality_gate is not None:
        pipeline.quality_gate = quality_gate
    if classes is not None:
        pipeline.classes = list(classes)
    if exclude_classes is not None:
        pipeline.exclude_classes = list(exclude_classes)
    if post_filters is not None:
        pipeline.post_filters = tuple(post_filters)
    if provenance:
        sha = None
        if isinstance(weights, (str, Path)) and Path(weights).is_file():
            sha = _weights.file_sha256(weights)
        pipeline.provenance = True
        pipeline.model_name = model_name
        pipeline.weights_sha256 = sha
    return pipeline


def list_models() -> list[dict]:
    return registry.list_models()


__all__ = ["list_models", "load", "register"]
