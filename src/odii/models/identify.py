"""Work out which built-in model a trained file belongs to, from the file itself.

``odii.load("best.pth")``, the command line and ODII Studio use this. It needs neither
PyTorch nor transformers, and it never runs code from the file.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ._peek import TensorShape, Unknown, peek

CHECKPOINT_EXTS = (".pt", ".pth", ".ckpt")
WEIGHT_EXTS = (*CHECKPOINT_EXTS, ".weights")
_COCO_COUNT = 80
_TITLES = {"rfdetr": "RF-DETR", "dfine": "D-FINE", "yolox": "YOLOX", "yolov9": "YOLOv9",
           "yolov7": "YOLOv7", "yolov4": "YOLOv4", "yolov3": "YOLOv3",
           "fasterrcnn": "Faster R-CNN"}
# variants whose name in upper case isn't how people write them
_VARIANT_TITLES = {"r50v2": "R50 v2", "mobilenet": "MobileNet", "mobilenet-320": "MobileNet 320"}
_EXPORT_ULTRALYTICS = (
    "{name} was trained with Ultralytics, whose checkpoints ODII can't open. Export it with "
    "`yolo export model={name} format=onnx`, then load the .onnx file."
)
_EXPORT_REPO = (
    "{name} comes from the original YOLOv5, YOLOv7 or YOLOv9 code, which ODII can't open. "
    "Export it with the export.py of the repository you trained it with, then load the .onnx file."
)
# (width, blocks in the third stage) of the YOLOX sizes ODII has settings for
_YOLOX_SIZES = {(32, 3): "s", (48, 6): "m", (64, 9): "l", (80, 12): "x"}


@dataclass
class ModelFile:
    """What a model file says about itself."""

    path: str
    kind: str  # "onnx", "bundle", "checkpoint" or "folder"
    model: str | None = None  # registered name, or None if it can't be told
    title: str | None = None  # for people, such as "D-FINE S"
    choices: list[str] = field(default_factory=list)  # names to pick from when model is None
    class_names: list[str] | None = None
    num_classes: int | None = None
    input_size: int | None = None
    needs: list[str] = field(default_factory=list)  # of "names", "config", "exp"
    problem: str | None = None  # why ODII can't load the file, and what to do

    @property
    def is_coco(self) -> bool:
        from ..pipeline import load_coco_names

        return self.num_classes == _COCO_COUNT and self.class_names in (None, load_coco_names())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def loadable_name(self) -> str:
        """The registered name to load the file with, or a ValueError that says what is missing."""
        name = Path(self.path).name
        if self.problem:
            raise ValueError(self.problem)
        if "config" in self.needs:
            raise ValueError(
                f"{name} is a custom Darknet model, which needs its .cfg file: pass config= "
                "(or --config on the command line)."
            )
        if "exp" in self.needs:
            raise ValueError(
                f"{name} is a custom-size YOLOX model, which needs its experiment file: pass "
                "exp= (or --exp on the command line)."
            )
        if self.model is None:
            raise ValueError(f"Can't tell which model {name} is; pass its name and weights=.")
        return self.model


def is_model_path(name) -> bool:
    """Whether ``name`` is a trained checkpoint or a Hugging Face model folder on disk."""
    path = Path(name)
    if path.suffix.lower() in WEIGHT_EXTS:
        return path.is_file()
    return is_model_folder(path)


def is_model_folder(path: Path) -> bool:
    return (path / "config.json").is_file() and any(path.glob("*.safetensors"))


def identify(path, *, config=None, exp=None) -> ModelFile:
    """Describe a checkpoint, model folder, ``.onnx`` file or ODII bundle.

    ``config`` and ``exp`` are the Darknet .cfg and the YOLOX experiment file, if there is one.
    A file ODII can't use comes back with ``problem`` set. A missing file raises.
    """
    path = Path(path)
    if (path / "odii.json").is_file():
        return _bundle(path)
    if is_model_folder(path):
        return _folder(path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    ext = path.suffix.lower()
    if ext == ".onnx":
        return _onnx(path)
    if ext == ".weights":
        return _darknet(path, config)
    if ext in CHECKPOINT_EXTS:
        return _checkpoint(path, exp)
    return ModelFile(
        str(path), "checkpoint",
        problem=f"{path.name} isn't a model file ODII knows. It opens .onnx, .pt, .pth, .ckpt "
                "and .weights files, Hugging Face model folders and ODII bundles.",
    )


def _named(info: ModelFile, model: str) -> ModelFile:
    family, _, variant = model.partition("-")
    info.model = model
    info.title = f"{_TITLES[family]} {_VARIANT_TITLES.get(variant, variant.upper())}".strip()
    return info


def _classes(info: ModelFile, count: int, names: list[str] | None = None) -> ModelFile:
    from ..pipeline import load_coco_names

    info.num_classes = count
    info.class_names = names
    if names is None:
        if count == _COCO_COUNT:
            info.class_names = load_coco_names()
        else:
            info.needs.append("names")
    return info


# -- bundles, folders and ONNX files ----------------------------------------------------------


def _bundle(path: Path) -> ModelFile:
    info = ModelFile(str(path), "bundle", title="ODII bundle")
    try:
        doc = json.loads((path / "odii.json").read_text(encoding="utf-8"))
        names = doc.get("class_names")
    except (OSError, ValueError, AttributeError):
        info.problem = f"{path.name}/odii.json is damaged. Export the bundle again."
        return info
    if isinstance(names, list):
        info.class_names, info.num_classes = [str(n) for n in names], len(names)
    return info


def _folder(path: Path) -> ModelFile:
    from .detr import _MODEL_TYPES, VARIANTS, _bundled, _flatten, _size_keys

    info = ModelFile(str(path), "folder")
    try:
        doc = json.loads((path / "config.json").read_text(encoding="utf-8"))
        labels = {int(k): str(v) for k, v in (doc.get("id2label") or {}).items()}
        family = _MODEL_TYPES.get(doc.get("model_type"))
        num_labels = int(doc.get("num_labels", 2))
    except (OSError, ValueError, TypeError, AttributeError):
        info.problem = f"{path.name}/config.json is damaged."
        return info
    if family is None:
        info.problem = (
            f"{path.name} is a {doc.get('model_type', 'different')} model. ODII loads RF-DETR and "
            "D-FINE folders; export other models to ONNX."
        )
        return info
    found = _flatten(doc)
    for variant in VARIANTS[family]:
        ref = _flatten(_bundled(family, variant))
        keys = [k for k in _size_keys(family) if k in found and k != "backbone_config.image_size"]
        if keys and all(found[k] == ref[k] for k in keys):
            # RF-DETR m and l have the same layers and differ in resolution
            size = found.get("backbone_config.image_size")
            if info.model is None or family != "rfdetr" or size == ref["backbone_config.image_size"]:
                _named(info, f"{family}-{variant}")
            if family != "rfdetr" or size == ref["backbone_config.image_size"]:
                break
    if info.model is None:
        info.problem = f"{path.name} does not match any {_TITLES[family]} size ODII has."
        return info
    try:
        size = json.loads((path / "preprocessor_config.json").read_text(encoding="utf-8"))["size"]
        info.input_size = int(size["height"] if isinstance(size, dict) else size)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    real = [labels[i] for i in sorted(labels) if labels[i] != "N/A"]
    if not real:  # transformers leaves out the default of two unnamed classes
        return _classes(info, num_labels)
    from .detr import _is_coco

    generic = all(re.fullmatch(r"(LABEL|class)_\d+", n) for n in real)
    return _classes(info, len(real), None if generic or _is_coco(real) else real)


def _onnx(path: Path) -> ModelFile:
    import warnings

    from .yolo_onnx import _metadata_names, load_yolo_onnx

    info = ModelFile(str(path), "onnx", title="YOLO-style ONNX")
    try:
        from ..runtime.onnx import OnnxStage  # noqa: F401  a missing onnxruntime isn't the file's fault

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipeline = load_yolo_onnx(path, device="cpu")
    except ImportError:
        raise
    except Exception as exc:  # noqa: BLE001  ONNX Runtime has its own exception types
        if "does not name its classes" in str(exc):
            info.needs.append("names")
        else:
            text = str(exc)
            info.problem = text if isinstance(exc, ValueError) else (
                f"{path.name} can't be opened as an ONNX model, or it is damaged."
            )
        return info
    info.input_size = int(pipeline.pre.size)
    meta = pipeline.model.session.get_modelmeta().custom_metadata_map
    names = _metadata_names(meta.get("names"))
    count = len(pipeline.class_names)
    if names is None:  # unlike a checkpoint, 80 unnamed classes here aren't assumed to be COCO
        info.num_classes = count
        info.needs.append("names")
        return info
    return _classes(info, count, names)


# -- Darknet ----------------------------------------------------------------------------------


def _darknet(path: Path, config) -> ModelFile:
    info = ModelFile(str(path), "checkpoint")
    if config is not None:
        from .._vendor.darknet.cfg import parse_cfg_file

        if not Path(config).is_file():
            raise FileNotFoundError(f"Darknet cfg not found: {config}")
        text = Path(config).read_text(encoding="utf-8", errors="replace")
        found = re.search(r"^\s*classes\s*=\s*(\d+)", text, re.MULTILINE)
        if found is None:
            info.problem = f"{Path(config).name} has no [yolo] sections."
            return info
        net = parse_cfg_file(config)[0]
        # these appear in every YOLOv4 cfg, and in no YOLOv3 one
        is_v4 = re.search(
            r"^\s*(activation\s*=\s*mish|scale_x_y\s*=|groups\s*=\s*(?!1\b)\d+)",
            text,
            re.MULTILINE,
        )
        _named(info, "yolov4" if is_v4 else "yolov3")
        info.input_size = int(net.get("width", 0)) or None
        return _classes(info, int(found.group(1)))
    size = path.stat().st_size
    for name, official in (("yolov3", 248007048), ("yolov4", 257717640)):
        if size == official:
            return _classes(_named(info, name), _COCO_COUNT)
    info.title, info.choices = "Darknet YOLO", ["yolov4", "yolov3"]
    info.needs = ["config", "names"]
    return info


# -- PyTorch ----------------------------------------------------------------------------------


def _checkpoint(path: Path, exp) -> ModelFile:
    info = ModelFile(str(path), "checkpoint")
    try:
        doc, modules = peek(path)
    except ValueError as exc:
        info.problem = str(exc)
        return info
    if any(m.split(".")[0] == "ultralytics" for m in modules):
        info.title, info.problem = "Ultralytics YOLO", _EXPORT_ULTRALYTICS.format(name=path.name)
        return info
    if "models.yolo" in modules:
        info.title, info.problem = "YOLOv5, v7 or v9", _EXPORT_REPO.format(name=path.name)
        return info
    shapes, args = _state(doc)
    for test in (_rfdetr, _dfine, _yolox, _yolov7, _yolov9):
        if test(info, shapes, args, exp):
            return info
    if _fasterrcnn(info, doc, args, modules):
        return info
    info.problem = (
        f"{path.name} isn't one of the models ODII has built in. Export it to ONNX, or wrap your "
        "network in odii.Pipeline."
    )
    return info


def _state(doc) -> tuple[dict[str, tuple[int, ...]], Any]:
    """The shapes of the weights the loaders would use, and the training arguments."""
    if not isinstance(doc, dict):
        return {}, None
    args = doc.get("args", doc.get("hyper_parameters"))
    ema = doc.get("ema")
    if isinstance(ema, dict) and isinstance(ema.get("module"), dict):
        state = ema["module"]
    elif isinstance(doc.get("model"), dict):
        state = doc["model"]
    elif isinstance(doc.get("state_dict"), dict):
        state = {k[len("model."):].removeprefix("_orig_mod."): v
                 for k, v in doc["state_dict"].items() if str(k).startswith("model.")}
    else:
        state = doc
    shapes = {str(k).removeprefix("module."): v.shape for k, v in state.items()
              if isinstance(v, TensorShape)}
    return shapes, args


def _arg(args, name):
    if isinstance(args, dict):
        return args.get(name)
    return args.__dict__.get(name) if isinstance(args, Unknown) else None


def _count(shapes, pattern: str) -> int:
    """How many different numbers the group in ``pattern`` takes over all the weights."""
    regex = re.compile(pattern)
    return len({m.group(1) for m in map(regex.match, shapes) if m})


def _rfdetr(info, shapes, args, exp) -> bool:
    head = shapes.get("class_embed.weight")
    if head is None or not any(k.startswith("backbone.0.") for k in shapes):
        return False
    from ._detr_checkpoints import _rfdetr_classes
    from .detr import VARIANTS, _bundled

    name = Path(info.path).name
    info.title = "RF-DETR"
    # newer rfdetr releases save an empty keypoint mask with detection models
    mask = shapes.get("_kp_active_mask")
    checked = (
        (k for k in shapes if k != "_kp_active_mask")
        if mask is not None and math.prod(mask) == 0
        else shapes
    )
    if (any("segmentation_head" in k or "keypoint" in k for k in checked)
            or _arg(args, "segmentation_head")
            or _arg(args, "use_grouppose_keypoints")):
        info.problem = (f"{name} is a segmentation or keypoint model. Only detection models are "
                        "supported.")
        return True
    prefix = "backbone.0.encoder.encoder.embeddings."
    patch = shapes.get(prefix + "patch_embeddings.projection.weight", (384, 3, 16, 16))
    table = shapes.get(prefix + "position_embeddings", (1, 1, 384))
    trained = math.isqrt(table[1] - 1) * patch[-1] if len(table) >= 2 and table[1] > 0 else 0
    layers = _count(shapes, r"transformer\.decoder\.layers\.(\d+)\.")
    for variant in VARIANTS["rfdetr"]:
        ref = _bundled("rfdetr", variant)
        bb = ref["backbone_config"]
        if (ref["decoder_layers"], bb["hidden_size"], bb["patch_size"]) != (layers, patch[0], patch[-1]):
            continue
        if info.model is None or trained == bb["image_size"]:  # m and l differ in resolution only
            _named(info, f"rfdetr-{variant}")
    if info.model is None:
        info.problem = f"{name} is an RF-DETR size ODII doesn't have. It loads n, s, m and l."
        return True
    ids, names = _rfdetr_classes(head[0], _arg(args, "class_names"))
    size = _arg(args, "resolution")
    info.input_size = int(size) if isinstance(size, int) and not isinstance(size, bool) else trained or None
    _classes(info, len(ids), names)
    return True


def dfine_input_size(anchor_count: int, levels: int) -> int | None:
    """The square size a D-FINE file was trained at, from the number of anchors it stores.

    There is one anchor on each cell of ``levels`` grids, whose strides end at 32.
    """
    strides = [32 >> i for i in range(levels)]
    per_block = sum((32 // s) ** 2 for s in strides)  # anchors on each 32 px square
    side = math.isqrt(anchor_count // per_block) if per_block else 0
    return side * 32 if side and side * side * per_block == anchor_count else None


def _dfine(info, shapes, args, exp) -> bool:
    head = shapes.get("decoder.dec_score_head.0.weight")
    stem = shapes.get("backbone.stem.stem4.conv.weight")
    if head is None or stem is None:
        return False
    from .detr import VARIANTS, _bundled

    info.title = "D-FINE"
    for variant in VARIANTS["dfine"]:
        ref = _bundled("dfine", variant)
        if ref["backbone_config"]["stem_channels"][-1] == stem[0] and ref["d_model"] == head[1]:
            _named(info, f"dfine-{variant}")
            break
    if info.model is None:
        info.problem = f"{Path(info.path).name} does not match any D-FINE size ODII has."
        return True
    anchors = shapes.get("decoder.anchors")
    info.input_size = dfine_input_size(anchors[1], ref["num_feature_levels"]) if anchors else None
    _classes(info, head[0])
    return True


def yolox_variant(shapes) -> str | None:
    """Which standard YOLOX size has these weights; None for tiny, nano and custom sizes."""
    stem = shapes.get("backbone.backbone.stem.conv.conv.weight", (0,))
    blocks = _count(shapes, r"backbone\.backbone\.dark3\.1\.m\.(\d+)\.")
    return _YOLOX_SIZES.get((stem[0], blocks))


def _yolox(info, shapes, args, exp) -> bool:
    head = shapes.get("head.cls_preds.0.weight")
    stem = shapes.get("backbone.backbone.stem.conv.conv.weight")
    if head is None or stem is None:
        return False
    variant = yolox_variant(shapes)
    _named(info, f"yolox-{variant or 's'}")
    if variant is None:
        info.title = "YOLOX, custom size"
        if exp is None:
            info.needs.append("exp")
    _classes(info, head[0])
    return True


def _yolov7(info, shapes, args, exp) -> bool:
    head = shapes.get("105.heads.0.head_conv.weight")
    if head is None:
        return False
    _classes(_named(info, "yolov7"), head[0] // 3 - 5)
    return True


def _yolov9(info, shapes, args, exp) -> bool:
    head = shapes.get("22.heads.0.class_conv.2.weight")
    if head is None:
        return False
    from .yolov9 import _SIZES

    found = (shapes.get("0.conv.weight", (0,))[0], "2.conv2.0.conv1.conv.weight" in shapes)
    for variant, size in _SIZES.items():
        if size == found:
            _named(info, f"yolov9-{variant}")
    if info.model is None:
        info.title = "YOLOv9"
        info.problem = f"{Path(info.path).name} is a YOLOv9 size ODII doesn't have. It loads t, s, m and c."
        return True
    _classes(info, head[0])
    return True


def _fasterrcnn(info, doc, args, modules) -> bool:
    """torchvision's detectors: Faster R-CNN loads, and the others are named."""
    from .fasterrcnn import (
        VARIANTS,
        class_count,
        find_state_dict,
        inspect_weights,
        is_torchvision_detector,
        variant_of,
        whole_model_message,
    )

    name = Path(info.path).name
    state = find_state_dict(doc)
    if not is_torchvision_detector(state):
        if any(m.startswith("torchvision.models.detection") for m in modules):
            info.title, info.problem = "torchvision model", whole_model_message(name)
            return True
        return False
    try:
        found = inspect_weights(state, name)
    except ValueError as exc:
        info.title, info.problem = "torchvision detector", str(exc)
        return True
    variant = variant_of(found, args, name)
    _named(info, f"fasterrcnn-{variant}")
    info.input_size = VARIANTS[variant]["size"]
    _classes(info, class_count(state["roi_heads.box_predictor.cls_score.weight"].shape[0]))
    return True
