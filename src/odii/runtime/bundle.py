"""Self-contained ODII bundle manifest serialization and torch-free loading."""

from __future__ import annotations

import json
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..models.detr import DetrPostprocessor, DetrPreprocessor
from ..models.fasterrcnn import FasterRCNNPostprocessor, ShortestEdgeResize
from ..models.yolov4 import StretchResize
from ..models.yolox import YoloxPostprocessor, YoloxPreprocessor
from ..pipeline import Pipeline
from ..post.filters import ClassFilter, SizeFilter, ZoneFilter
from ..post.yolo_nms import YoloNMS
from ..pre.hooks import CLAHE, ComposePre, ROICrop, Windowing
from ..pre.letterbox import Letterbox
from ..pre.quality import InputQualityGate
from .onnx import OnnxStage, coreml_available

SCHEMA_VERSION = 1
MANIFEST_NAME = "odii.json"
#: YOLOX files below this size run faster as a CoreML MLProgram; larger ones run faster as a
#: NeuralNetwork
_COREML_YOLOX_MLPROGRAM_MAX_BYTES = 150_000_000
#: full-precision RF-DETR files are larger than this; half-precision ones are smaller and run
#: faster on the CPU than on CoreML
_RFDETR_FP32_MIN_BYTES = 80_000_000


def _serialize_size(size: int | tuple[int, int]) -> int | list[int]:
    if isinstance(size, tuple):
        if len(size) == 2 and size[0] == size[1]:
            return int(size[0])
        return [int(v) for v in size]
    return int(size)


def _serialize_pre(pre: Any) -> dict[str, Any]:
    if isinstance(pre, Letterbox):
        return {
            "type": "Letterbox",
            "size": _serialize_size(pre.size),
            "stride": int(pre.stride),
            "pad_value": int(pre.pad_value),
        }
    if isinstance(pre, YoloxPreprocessor):
        return {
            "type": "YoloxPreprocessor",
            "size": _serialize_size(pre.size),
        }
    if isinstance(pre, StretchResize):
        return {
            "type": "StretchResize",
            "width": int(pre.width),
            "height": int(pre.height),
        }
    if isinstance(pre, DetrPreprocessor):
        return {
            "type": "DetrPreprocessor",
            "size": [int(pre.size[0]), int(pre.size[1])],
            "resize": pre.resize,
            "normalize": bool(pre.normalize),
            "stride": int(pre.stride),
            "min_size": None if pre.min_size is None else int(pre.min_size),
        }
    if isinstance(pre, ShortestEdgeResize):
        # max_size follows size, so the pair it was built with keeps the arithmetic exact
        return {
            "type": "ShortestEdgeResize",
            "size": int(pre.size),
            "base_size": int(pre._base_size),
            "base_max_size": pre._base_max_size,
            "stride": int(pre.stride),
        }
    raise ValueError(f"Unsupported preprocessor for ODII bundle manifest: {type(pre).__name__}")


def _deserialize_pre(cfg: dict[str, Any]):
    pre_type = cfg.get("type")
    if pre_type == "Letterbox":
        return Letterbox(
            size=cfg["size"],
            stride=cfg.get("stride", 32),
            pad_value=cfg.get("pad_value", 114),
        )
    if pre_type == "YoloxPreprocessor":
        raw_size = cfg["size"]
        if isinstance(raw_size, list):
            pre = YoloxPreprocessor(size=int(raw_size[0]))
            pre.size = (int(raw_size[0]), int(raw_size[1]))
            return pre
        return YoloxPreprocessor(size=int(raw_size))
    if pre_type == "StretchResize":
        return StretchResize(width=int(cfg["width"]), height=int(cfg["height"]))
    if pre_type == "DetrPreprocessor":
        return DetrPreprocessor(
            size=tuple(int(v) for v in cfg["size"]),
            resize=cfg.get("resize", "linear"),
            normalize=bool(cfg.get("normalize", False)),
            stride=int(cfg.get("stride", 32)),
            min_size=cfg.get("min_size"),
        )
    if pre_type == "ShortestEdgeResize":
        pre = ShortestEdgeResize(cfg["base_size"], cfg["base_max_size"], cfg["stride"])
        pre.size = cfg["size"]
        return pre
    raise ValueError(f"Unknown preprocessor type in ODII bundle manifest: {pre_type!r}")


def _serialize_post(post: Any) -> dict[str, Any]:
    if isinstance(post, YoloNMS):
        return {
            "type": "YoloNMS",
            "agnostic": bool(post.agnostic),
            "round_boxes": bool(post.round_boxes),
            "merger": str(post.merger),
            "max_det": int(post.max_det),
            "max_nms": int(post.max_nms),
        }
    if isinstance(post, YoloxPostprocessor):
        return {
            "type": "YoloxPostprocessor",
            "num_classes": int(post.num_classes),
        }
    if isinstance(post, DetrPostprocessor):
        return {
            "type": "DetrPostprocessor",
            "num_classes": int(post.num_classes),
            "class_ids": None if post.class_ids is None else [int(c) for c in post.class_ids],
            "max_dets": int(post.max_dets),
        }
    if isinstance(post, FasterRCNNPostprocessor):
        return {
            "type": "FasterRCNNPostprocessor",
            "num_classes": int(post.num_classes),
            "class_ids": None if post.class_ids is None else [int(c) for c in post.class_ids],
            "max_dets": int(post.max_dets),
        }
    raise ValueError(f"Unsupported postprocessor for ODII bundle manifest: {type(post).__name__}")


def _deserialize_post(cfg: dict[str, Any]):
    post_type = cfg.get("type")
    if post_type == "YoloNMS":
        return YoloNMS(
            agnostic=bool(cfg.get("agnostic", False)),
            round_boxes=bool(cfg.get("round_boxes", False)),
            merger=str(cfg.get("merger", "nms")),
            max_det=int(cfg.get("max_det", 300)),
            max_nms=int(cfg.get("max_nms", 30000)),
        )
    if post_type == "YoloxPostprocessor":
        return YoloxPostprocessor(num_classes=int(cfg.get("num_classes", 80)))
    if post_type == "DetrPostprocessor":
        class_ids = cfg.get("class_ids")
        return DetrPostprocessor(
            num_classes=int(cfg["num_classes"]),
            class_ids=None if class_ids is None else [int(c) for c in class_ids],
            max_dets=int(cfg.get("max_dets", 300)),
        )
    if post_type == "FasterRCNNPostprocessor":
        return FasterRCNNPostprocessor(
            num_classes=int(cfg["num_classes"]),
            class_ids=cfg.get("class_ids"),
            max_dets=int(cfg["max_dets"]),
        )
    raise ValueError(f"Unknown postprocessor type in ODII bundle manifest: {post_type!r}")


_SUPPORTED_PRE_HOOK_TYPES = (ROICrop, Windowing, CLAHE)
_SUPPORTED_POST_FILTER_TYPES = (SizeFilter, ZoneFilter, ClassFilter)


def _deserialize_pre_hook(cfg: dict[str, Any]):
    hook_type = cfg.get("type")
    if hook_type == "ROICrop":
        return ROICrop(tuple(cfg["xyxy"]))
    if hook_type == "Windowing":
        return Windowing(
            mode=cfg.get("mode", "percentile"),
            low=cfg.get("low", 1.0),
            high=cfg.get("high", 99.0),
            level=cfg.get("level"),
            width=cfg.get("width"),
        )
    if hook_type == "CLAHE":
        return CLAHE(
            clip_limit=cfg.get("clip_limit", 2.0),
            tile_grid_size=tuple(cfg.get("tile_grid_size", (8, 8))),
        )
    if hook_type == "ComposePre":
        return ComposePre([_deserialize_pre_hook(h) for h in cfg.get("hooks", ())])
    raise ValueError(f"Unknown pre_hook type in ODII bundle manifest: {hook_type!r}")


def _deserialize_quality_gate(cfg: dict[str, Any] | None) -> InputQualityGate | None:
    if cfg is None:
        return None
    gate_type = cfg.get("type")
    if gate_type != "InputQualityGate":
        raise ValueError(f"Unknown quality_gate type in ODII bundle manifest: {gate_type!r}")
    return InputQualityGate(
        min_blur=cfg.get("min_blur"),
        max_dark_ratio=cfg.get("max_dark_ratio"),
        max_bright_ratio=cfg.get("max_bright_ratio"),
        min_std=cfg.get("min_std"),
        action=cfg.get("action", "flag"),
        max_dim=cfg.get("max_dim", 320),
        dark_threshold=cfg.get("dark_threshold", 15),
        bright_threshold=cfg.get("bright_threshold", 240),
    )


def _deserialize_post_filter(cfg: dict[str, Any]):
    flt_type = cfg.get("type")
    if flt_type == "SizeFilter":
        return SizeFilter(
            min_area=cfg.get("min_area"),
            max_area=cfg.get("max_area"),
            min_width=cfg.get("min_width"),
            max_width=cfg.get("max_width"),
            min_height=cfg.get("min_height"),
            max_height=cfg.get("max_height"),
            min_aspect=cfg.get("min_aspect"),
            max_aspect=cfg.get("max_aspect"),
        )
    if flt_type == "ZoneFilter":
        return ZoneFilter(
            polygons=cfg["polygons"],
            mode=cfg.get("mode", "center"),
        )
    if flt_type == "ClassFilter":
        return ClassFilter(
            classes=cfg.get("classes"),
            exclude_classes=cfg.get("exclude_classes"),
        )
    raise ValueError(f"Unknown post_filter type in ODII bundle manifest: {flt_type!r}")


def serialize_pipeline_manifest(
    pipeline: Pipeline,
    *,
    model_name: str | None = None,
    onnx_filename: str = "model.onnx",
    source_weights_sha256: str | None = None,
    onnx_sha256: str | None = None,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Serialize a :class:`Pipeline` configuration into a JSON-compatible manifest dict."""
    pre_cfg = _serialize_pre(pipeline.pre)
    post_cfg = _serialize_post(pipeline.post)

    omitted_hooks: list[str] = []

    pre_hook_cfgs: list[dict[str, Any]] = []
    for hook in pipeline.pre_hooks.hooks:
        if isinstance(hook, _SUPPORTED_PRE_HOOK_TYPES):
            pre_hook_cfgs.append(hook.to_config())
        elif allow_partial:
            omitted_hooks.append(type(hook).__name__)
        else:
            raise ValueError(
                f"Cannot serialize custom pre_hook {type(hook).__name__!r}; "
                "pass allow_partial=True to omit it."
            )

    quality_gate_cfg: dict[str, Any] | None = None
    if pipeline.quality_gate is not None:
        if isinstance(pipeline.quality_gate, InputQualityGate):
            quality_gate_cfg = pipeline.quality_gate.to_config()
        elif allow_partial:
            omitted_hooks.append(type(pipeline.quality_gate).__name__)
        else:
            raise ValueError(
                f"Cannot serialize custom quality_gate {type(pipeline.quality_gate).__name__!r}; "
                "pass allow_partial=True to omit it."
            )

    post_filter_cfgs: list[dict[str, Any]] = []
    for flt in pipeline.post_filters:
        if isinstance(flt, _SUPPORTED_POST_FILTER_TYPES):
            post_filter_cfgs.append(flt.to_config())
        elif allow_partial:
            omitted_hooks.append(type(flt).__name__)
        else:
            raise ValueError(
                f"Cannot serialize custom post_filter {type(flt).__name__!r}; "
                "pass allow_partial=True to omit it."
            )

    conf_val: float | dict[str | int, float]
    if isinstance(pipeline.conf, dict):
        conf_val = {k: float(v) for k, v in pipeline.conf.items()}
    else:
        conf_val = float(pipeline.conf)

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_name": model_name if model_name is not None else pipeline.model_name,
        "onnx_filename": onnx_filename,
        "source_weights_sha256": source_weights_sha256,
        "onnx_sha256": onnx_sha256,
        "model": {
            "input_format": pipeline.model.input_format,
            "output_format": pipeline.model.output_format,
            "num_classes": pipeline.model.num_classes,
        },
        "pre": pre_cfg,
        "post": post_cfg,
        "pre_hooks": pre_hook_cfgs,
        "quality_gate": quality_gate_cfg,
        "post_filters": post_filter_cfgs,
        "classes": list(pipeline.classes) if pipeline.classes is not None else None,
        "exclude_classes": (
            list(pipeline.exclude_classes) if pipeline.exclude_classes is not None else None
        ),
        "conf": conf_val,
        "iou": float(pipeline.iou),
        "class_names": list(pipeline.class_names),
        "partial": bool(omitted_hooks),
        "omitted_hooks": omitted_hooks,
    }
    if isinstance(pipeline.post, (DetrPostprocessor, FasterRCNNPostprocessor)):
        # CoreML fails or drifts on these graphs, so they use CPU unless providers= is given
        manifest["default_providers"] = ["CPUExecutionProvider"]
    return manifest


def write_manifest(manifest: dict[str, Any], bundle_dir: str | Path) -> Path:
    """Write ``odii.json`` inside ``bundle_dir`` and return its path."""
    target_dir = Path(bundle_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def _coreml_ready() -> bool:
    try:
        import onnxruntime as ort
    except ImportError:
        return False
    return coreml_available(ort)


def _cuda_ready() -> bool:
    try:
        import onnxruntime as ort
    except ImportError:
        return False
    return "CUDAExecutionProvider" in ort.get_available_providers()


def _onnx_has_fp16(onnx_path: Path) -> bool | None:
    """Return True if the ONNX graph has float16 inputs/initializers, False if pure fp32, else None."""
    try:
        import onnx
        from onnx import TensorProto
    except ImportError:
        return None
    try:
        model = onnx.load(str(onnx_path), load_external_data=False)
    except Exception:  # noqa: BLE001 - fall back to size heuristic if ONNX cannot be parsed
        return None
    fp16 = TensorProto.FLOAT16
    for value in model.graph.input:
        if value.type.tensor_type.elem_type == fp16:
            return True
    for init in model.graph.initializer:
        if init.data_type == fp16:
            return True
    return False


def _coreml_format(post_type: str | None, onnx_path: Path) -> str:
    """The CoreML model format that suits this bundle."""
    if post_type == "DetrPostprocessor":
        return "MLProgram"  # RF-DETR does not run well, or at all, as a NeuralNetwork
    if (
        post_type == "YoloxPostprocessor"
        and onnx_path.stat().st_size < _COREML_YOLOX_MLPROGRAM_MAX_BYTES
    ):
        return "MLProgram"
    return "NeuralNetwork"


def _is_half_rfdetr(input_format: str | None, onnx_path: Path, dtype: str | None = None) -> bool:
    if input_format != "detr_rgb_imagenet_nchw":
        return False
    if isinstance(dtype, str):
        norm = dtype.strip().lower()
        if norm in ("fp16", "float16", "half"):
            return True
        if norm in ("fp32", "float32", "float"):
            return False
    if onnx_path.stat().st_size >= _RFDETR_FP32_MIN_BYTES:
        return False
    has_fp16 = _onnx_has_fp16(onnx_path)
    if has_fp16 is not None:
        return has_fp16
    return True


def load_bundle(
    bundle_dir: str | Path,
    *,
    providers: Sequence[str] | None = None,
    provenance: bool = False,
    _session: Any = None,
    _coreml_cache: bool = True,
) -> Pipeline:
    """Load an ODII bundle directory into a torch-free :class:`Pipeline` backed by :class:`OnnxStage`."""
    root = Path(bundle_dir)
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"ODII bundle manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    version = manifest.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported ODII bundle schema_version {version!r}; expected {SCHEMA_VERSION}."
        )

    if manifest.get("partial"):
        omitted = manifest.get("omitted_hooks") or []
        warnings.warn(
            f"Loaded partial ODII bundle; omitted hooks: {', '.join(str(h) for h in omitted)}",
            UserWarning,
            stacklevel=2,
        )

    onnx_filename = manifest.get("onnx_filename", "model.onnx")
    onnx_path = root / onnx_filename
    if _session is None and not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found in bundle: {onnx_path}")

    model_cfg = manifest.get("model") or {}
    post_type = (manifest.get("post") or {}).get("type")
    if providers is None:
        providers = manifest.get("default_providers")
        # Older ODII versions wrote this CPU default because CoreML failed on these graphs.
        # CUDA runs both FP32 and FP16 DETR graphs; CoreML only skips half-precision RF-DETR.
        if (
            providers is not None
            and list(providers) == ["CPUExecutionProvider"]
            and post_type == "DetrPostprocessor"
            and (
                _cuda_ready()
                or (
                    _coreml_ready()
                    and not (
                        _session is None
                        and _is_half_rfdetr(
                            model_cfg.get("input_format"),
                            onnx_path,
                            model_cfg.get("dtype"),
                        )
                    )
                )
            )
        ):
            providers = None
        elif post_type == "FasterRCNNPostprocessor" and _cuda_ready():
            providers = None  # CUDA, with the CPU as fallback; CoreML is never there beside it
    stage = OnnxStage(
        onnx_path if _session is None else None,
        providers=providers,
        input_format=model_cfg.get("input_format"),
        output_format=model_cfg.get("output_format"),
        num_classes=model_cfg.get("num_classes"),
        coreml_format=None if _session is not None else _coreml_format(post_type, onnx_path),
        coreml_cache=_coreml_cache,
        session=_session,
    )

    pre = _deserialize_pre(manifest["pre"])
    post = _deserialize_post(manifest["post"])
    pre_hooks = [_deserialize_pre_hook(h) for h in manifest.get("pre_hooks") or ()]
    quality_gate = _deserialize_quality_gate(manifest.get("quality_gate"))
    post_filters = [_deserialize_post_filter(f) for f in manifest.get("post_filters") or ()]

    class_names = manifest.get("class_names")
    raw_conf = manifest.get("conf", 0.5)
    if isinstance(raw_conf, dict):
        name_set = set(class_names or ())
        conf_val: float | dict[str | int, float] = {
            int(k) if isinstance(k, str) and k.isdigit() and k not in name_set else k: v
            for k, v in raw_conf.items()
        }
    else:
        conf_val = raw_conf

    return Pipeline(
        pre,
        stage,
        post,
        class_names=class_names,
        conf=conf_val,
        iou=manifest.get("iou", 0.45),
        pre_hooks=pre_hooks,
        quality_gate=quality_gate,
        classes=manifest.get("classes"),
        exclude_classes=manifest.get("exclude_classes"),
        post_filters=post_filters,
        provenance=provenance,
        model_name=manifest.get("model_name"),
        weights_sha256=manifest.get("onnx_sha256"),
    )
