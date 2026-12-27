from __future__ import annotations

import numbers
from pathlib import Path

from . import registry
from . import weights as _weights
from .registry import register


def _bundle_providers(device, providers):
    """ONNX Runtime providers for a bundle from device=, unless providers= is given."""
    if providers is not None or device in (None, "auto"):
        return providers
    kind, _, index = str(device).partition(":")
    if kind == "cpu" and not index:
        return ["CPUExecutionProvider"]
    if kind == "cuda" and (not index or index.isdigit()):
        if index:
            return [("CUDAExecutionProvider", {"device_id": int(index)}), "CPUExecutionProvider"]
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if kind == "mps" and not index:
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    raise ValueError(
        f"device={device!r} doesn't apply to an ODII bundle; use 'auto', 'cpu', 'cuda' or 'mps'."
    )


def _check_conf(conf) -> None:
    values = conf.values() if isinstance(conf, dict) else (conf,)
    for value in values:
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not 0 <= value <= 1:
            raise ValueError(
                f"conf must be a number from 0 to 1, or a dict of them per class, got {conf!r}"
            )


def _pop_thresholds(kwargs: dict) -> dict:
    """The conf= and iou= given to `load`, checked, to set on the loaded pipeline."""
    given = {k: v for k in ("conf", "iou") if (v := kwargs.pop(k, None)) is not None}
    if "conf" in given:
        _check_conf(given["conf"])
    iou = given.get("iou", 0)
    if isinstance(iou, bool) or not isinstance(iou, numbers.Real) or not 0 <= iou <= 1:
        raise ValueError(f"iou must be a number from 0 to 1, got {iou!r}")
    return given


def _refuse_training_files(kwargs: dict, what: str) -> None:
    for option in ("config", "exp"):
        if kwargs.pop(option, None) is not None:
            raise ValueError(f"{option} doesn't apply to {what}.")


def _model_in(path, kwargs: dict) -> str | None:
    """The registered name for a trained file or folder, or None if ``path`` is a name itself."""
    from .models.identify import WEIGHT_EXTS, identify, is_model_path

    if registry.has(str(path)):
        return None
    if is_model_path(path):
        return identify(path, config=kwargs.get("config"), exp=kwargs.get("exp")).loadable_name()
    if Path(path).suffix.lower() in (*WEIGHT_EXTS, ".onnx"):
        raise FileNotFoundError(f"Model file not found: {path}")
    return None


def _bundle_input_size(pipeline) -> tuple[int, int]:
    pre = pipeline.pre
    if not hasattr(pre, "size"):  # StretchResize keeps width and height instead
        return int(pre.height), int(pre.width)
    if isinstance(pre.size, tuple):
        return int(pre.size[0]), int(pre.size[1])
    return int(pre.size), int(pre.size)


def _check_bundle_size(pipeline, size) -> None:
    from .models.fasterrcnn import ShortestEdgeResize

    if isinstance(pipeline.pre, ShortestEdgeResize):  # size is the shorter side, not a shape
        matches = not isinstance(size, (tuple, list)) and int(size) == pipeline.pre.size
        have = f"shorter side {pipeline.pre.size}"
    else:
        want = tuple(int(v) for v in size) if isinstance(size, (tuple, list)) else (int(size),) * 2
        height, width = _bundle_input_size(pipeline)
        matches = want == (height, width)
        have = f"input size {height}x{width}"
    if not matches:
        raise ValueError(
            f"size={size} doesn't match this bundle's {have}; "
            "the input size is set when the bundle is exported."
        )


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
    """Build a Pipeline for a registered model, a trained file, or an ODII bundle.

    ``name`` is a registered name with ``weights=``, or just the path of a checkpoint, a
    Hugging Face model folder, a YOLO-style ``.onnx`` file or a bundle. For a checkpoint or
    folder, ODII reads from the file which model it is.

    Checkpoints load in PyTorch's safe mode. A file that holds pickled Python
    objects needs ``trust=True``, which lets the file run code. Use it only for
    files whose source you trust. Bundles ignore ``trust``.

    ``conf`` (a number, or a dict per class) and ``iou`` set the thresholds that the
    detector uses when a call doesn't pass its own.

    For a bundle, ``device`` ("auto", "cpu", "cuda" or "mps"), ``class_names``, ``conf``
    and ``iou`` replace the bundle's own values. ``size`` must match the bundle's input
    size, and ``dtype`` and ``fixed_size`` raise, because the bundle fixes them at export.
    """
    from . import _opencv

    _opencv.require()  # pipelines import cv2 as they go; explain a missing library first
    from .pipeline import Pipeline

    thresholds = _pop_thresholds(kwargs)
    bundle_path = Path(name)
    # bundles carry their own weights, so weights= means the model, even next to a same-named folder
    if weights is None and (bundle_path / "odii.json").is_file():
        from .pipeline import _resolve_names
        from .runtime.bundle import load_bundle

        if dtype is not None or fixed_size is not None:
            raise ValueError(
                "dtype and fixed_size don't apply to an ODII bundle; they are set when it is exported."
            )
        _refuse_training_files(kwargs, "an ODII bundle")
        size = kwargs.pop("size", None)
        pipeline = load_bundle(
            bundle_path,
            providers=_bundle_providers(device, providers),
            provenance=provenance,
            _session=_session,
        )
        if size is not None:
            _check_bundle_size(pipeline, size)
        if class_names is not None:
            names = _resolve_names(class_names)
            num_classes = getattr(pipeline.model, "num_classes", None)
            if num_classes is not None and len(names) != num_classes:
                raise ValueError(
                    f"class_names has {len(names)} names, but this bundle has {num_classes} classes."
                )
            pipeline.class_names = names
        for key, value in thresholds.items():
            setattr(pipeline, key, value)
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

    if (bundle_path / "odii.json").is_file() and not registry.has(str(name)):
        raise ValueError(
            f"{name} is an ODII bundle, which holds its own weights; leave out weights= "
            "(--weights)."
        )

    model_name = name
    onnx_file = (
        weights is None and bundle_path.suffix.lower() == ".onnx" and bundle_path.is_file()
    )
    if onnx_file:
        from .models.yolo_onnx import load_yolo_onnx

        if dtype is not None or fixed_size is not None or trust:
            raise ValueError("dtype, fixed_size and trust don't apply to an .onnx file.")
        _refuse_training_files(kwargs, "an .onnx file")
        pipeline = load_yolo_onnx(
            bundle_path, device=device, class_names=class_names, providers=providers,
            _session=_session, **kwargs,
        )
        weights, model_name = bundle_path, bundle_path.stem
    else:
        if weights is None:
            found = _model_in(name, kwargs)
            if found is not None:
                weights, name = Path(name), found
                model_name = name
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
                    f"{name!r} needs transformers; install it with "
                    '`pip install "pyodii[detr]"` or run `odii setup`'
                ) from exc
            if root not in ("torch", "torchvision"):
                raise
            raise ImportError(
                f"{name!r} needs PyTorch; install it with "
                '`pip install "pyodii[torch]"` or run `odii setup` '
                "(exported ONNX bundles only need `pyodii[onnx]`)"
            ) from exc
    if isinstance(pipeline, Pipeline) and pipeline.model_name is None:
        pipeline.model_name = str(model_name)  # names evaluation reports
    for key, value in thresholds.items():
        setattr(pipeline, key, value)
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
