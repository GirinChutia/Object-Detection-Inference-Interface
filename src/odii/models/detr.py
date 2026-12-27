"""RF-DETR and D-FINE through Hugging Face transformers (`pyodii[detr]`).

Preprocessing and postprocessing are NumPy, with torch only when the input is a torch
tensor, so this module imports without torch or transformers. The model code is imported
in `build` and `load_config`.
"""

from __future__ import annotations

import contextlib
import functools
import json
import re
import sys
import warnings
from importlib.resources import files
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..detections import Detections
from ..pipeline import Pipeline, _resolve_names, load_coco_names
from ..pre.letterbox import fit_to_stride
from ..stages import ModelStage, Postprocessor, PreprocessMeta, Preprocessor
from ._catalog import DETR_HUB_IDS as HUB_IDS
from ._catalog import DETR_SIZES as DEFAULT_SIZES

INPUT_FORMAT = "detr_logits_cxcywh"
VARIANTS = {"rfdetr": ("n", "s", "m", "l"), "dfine": ("n", "s", "m", "l", "x")}
MAX_DETS = 300
_TITLES = {"rfdetr": "RF-DETR", "dfine": "D-FINE", "rf_detr": "RF-DETR", "d_fine": "D-FINE"}
_MODEL_TYPES = {"rf_detr": "rfdetr", "d_fine": "dfine"}
_CHECKPOINT_EXTS = (".pth", ".pt", ".ckpt")
_HUB_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
_MIN_TRANSFORMERS = "5.20"
_TRANSFORMERS_HINT = (
    'RF-DETR and D-FINE need transformers >= 5.20; install with `pip install "pyodii[detr]"`'
)
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
# spellings used by RF-DETR and D-FINE that differ from ODII's COCO names
_COCO_SPELLINGS = {"motorcycle": "motorbike", "airplane": "aeroplane", "couch": "sofa",
                   "tv": "tvmonitor"}


def _bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """RGB copy of `image`. cvtColor does it in one pass; other inputs keep the slicing path,
    which fails (or differs) where cvtColor would not."""
    if (isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.ndim == 3
            and image.shape[2] == 3 and image.size):
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(image[:, :, ::-1])


class DetrPreprocessor(Preprocessor):
    """Stretch the image to `size` (h, w), without padding, and return RGB NCHW float32.

    resize="linear" is plain float32 bilinear without antialiasing (RF-DETR). resize="pil"
    is PIL's antialiased bilinear on uint8 (D-FINE). `normalize` adds ImageNet mean/std.
    """

    fixed_size = True

    def __init__(self, size=640, resize: str = "linear", normalize: bool = False,
                 stride: int = 32, min_size: int | None = None):
        self.stride = stride  # input sizes are multiples of this
        self.min_size = min_size  # below this the model has too few positions for its queries
        # kept as given here; build() has already fitted it
        h, w = size if isinstance(size, (tuple, list)) else (size, size)
        if int(h) <= 0 or int(w) <= 0:
            raise ValueError(f"size must be positive, got {size!r}")
        self._size = (int(h), int(w))
        if resize not in ("linear", "pil"):
            raise ValueError(f"resize must be 'linear' or 'pil', got {resize!r}")
        self.resize = resize
        self.normalize = bool(normalize)
        self.output_format = "detr_rgb_imagenet_nchw" if normalize else "detr_rgb01_nchw"

    @property
    def size(self) -> tuple[int, int]:
        return self._size

    @size.setter
    def size(self, value) -> None:
        h, w = value if isinstance(value, (tuple, list)) else (value, value)
        fitted = (fit_to_stride(h, self.stride), fit_to_stride(w, self.stride))
        low = self.min_size or 0
        if min(fitted) < low:
            warnings.warn(f"input size {min(fitted)} is too small for this model; using {low}",
                          UserWarning, stacklevel=2)
        self._size = tuple(max(low, v) for v in fitted)

    def _fill(self, image: np.ndarray, dst: np.ndarray) -> PreprocessMeta:
        h, w = image.shape[:2]
        in_h, in_w = self.size
        rgb = _bgr_to_rgb(image)
        if self.resize == "pil":
            resized = Image.fromarray(rgb).resize((in_w, in_h), Image.Resampling.BILINEAR)
            out = np.asarray(resized, dtype=np.float32) / 255.0
        else:
            out = cv2.resize(rgb.astype(np.float32), (in_w, in_h),
                             interpolation=cv2.INTER_LINEAR) / 255.0
        if self.normalize:
            out = (out - _MEAN) / _STD
        dst[:] = out.transpose(2, 0, 1)
        return PreprocessMeta((h, w), self.size, (in_w / w, in_h / h))

    def __call__(self, image: np.ndarray, device=None) -> tuple[np.ndarray, PreprocessMeta]:
        batch, metas = self.pre_batch([image], device)
        return batch, metas[0]

    def pre_batch(self, images, device=None) -> tuple[np.ndarray, list[PreprocessMeta]]:
        imgs = list(images)
        in_h, in_w = self.size
        batch = np.empty((len(imgs), 3, in_h, in_w), dtype=np.float32)
        metas = [self._fill(image, batch[i]) for i, image in enumerate(imgs)]
        return batch, metas


def _sigmoid(x: np.ndarray) -> np.ndarray:
    e = np.exp(-np.abs(x))  # never overflows; both branches stay in (0, 1]
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def _to_detections(scores, cls, boxes, counts, metas) -> list[Detections]:
    out: list[Detections] = []
    start = 0
    for meta, n in zip(metas, counts):
        end = start + n
        if n == 0:
            out.append(Detections.empty())
        else:
            h, w = meta.orig_size
            b = boxes[start:end]
            xyxy = np.concatenate([b[:, :2] - b[:, 2:] * 0.5, b[:, :2] + b[:, 2:] * 0.5], axis=1)
            xyxy *= np.array([w, h, w, h], dtype=np.float32)
            xyxy[:, 0::2] = np.clip(xyxy[:, 0::2], 0, w)
            xyxy[:, 1::2] = np.clip(xyxy[:, 1::2], 0, h)
            out.append(Detections(xyxy, scores[start:end], cls[start:end]))
        start = end
    return out


class DetrPostprocessor(Postprocessor):
    """Best `max_dets` (query, class) pairs over all queries and classes. No NMS.

    `raw` is (logits [N, Q, C], boxes [N, Q, 4]) with boxes normalized cxcywh, as torch
    tensors or NumPy arrays. `class_ids` lists the logit columns that are real classes, in
    output order; None means all of them. Class ids are renumbered 0..len(class_ids)-1.
    `iou` is ignored, because DETR-style models do not need NMS.
    """

    input_format = INPUT_FORMAT

    def __init__(self, num_classes: int, class_ids=None, max_dets: int = MAX_DETS):
        if class_ids is not None:
            class_ids = [int(c) for c in class_ids]
            if len(class_ids) != num_classes:
                raise ValueError(f"class_ids has {len(class_ids)} entries, "
                                 f"expected num_classes={num_classes}")
        if max_dets < 1:
            raise ValueError(f"max_dets must be >= 1, got {max_dets}")
        self.num_classes = num_classes
        self.class_ids = class_ids
        self.max_dets = max_dets

    def _select_torch(self, logits, boxes, conf: float):
        import torch

        x = logits.float()
        if self.class_ids is not None:
            x = x[:, :, torch.as_tensor(self.class_ids, device=x.device)]
        n, q, k = x.shape
        flat = torch.sigmoid(x).reshape(n, q * k)
        flat = torch.nan_to_num(flat, nan=float("-inf"))
        top = min(self.max_dets, q * k)
        order = torch.sort(flat, dim=1, descending=True, stable=True).indices[:, :top]
        vals = flat.gather(1, order)
        keep = torch.isfinite(vals) & (vals >= conf)
        rows, cols = keep.nonzero(as_tuple=True)
        flat_idx = order[rows, cols]
        boxes_t = torch.as_tensor(boxes, device=x.device)
        kept_boxes = boxes_t[rows, flat_idx // k].float()
        counts = keep.sum(dim=1).tolist()
        return (vals[rows, cols].cpu().numpy(), (flat_idx % k).cpu().numpy(),
                kept_boxes.cpu().numpy(), counts)

    def _select_numpy(self, logits, boxes, conf: float):
        x = np.asarray(logits, dtype=np.float32)
        if self.class_ids is not None:
            x = x[:, :, self.class_ids]
        n, q, k = x.shape
        flat = _sigmoid(x).reshape(n, q * k)
        flat = np.where(np.isnan(flat), -np.inf, flat)
        top = min(self.max_dets, q * k)
        order = np.argsort(-flat, axis=1, kind="stable")[:, :top]
        vals = np.take_along_axis(flat, order, axis=1)
        keep = np.isfinite(vals) & (vals >= conf)
        rows, cols = np.nonzero(keep)
        flat_idx = order[rows, cols]
        kept_boxes = np.asarray(boxes, dtype=np.float32)[rows, flat_idx // k]
        counts = keep.sum(axis=1).tolist()
        return vals[rows, cols], flat_idx % k, kept_boxes, counts

    def _post(self, raw, metas, conf: float) -> list[Detections]:
        if not metas:
            return []
        logits, boxes = raw
        torch = sys.modules.get("torch")
        if torch is not None and isinstance(logits, torch.Tensor):
            scores, cls, kept, counts = self._select_torch(logits, boxes, conf)
        else:
            scores, cls, kept, counts = self._select_numpy(logits, boxes, conf)
        return _to_detections(scores.astype(np.float32), cls.astype(np.int64), kept,
                              counts, metas)

    def __call__(self, raw, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        return self._post(raw, [meta], conf)[0]

    def post_batch(self, raw, metas: list[PreprocessMeta], conf: float,
                   iou: float) -> list[Detections]:
        return self._post(raw, metas, conf)


@functools.cache
def _detr_module_class():
    import torch

    class DetrModule(torch.nn.Module):
        """Wraps a transformers DETR-style model; forward returns (logits, pred_boxes)."""

        def __init__(self, hf):
            super().__init__()
            self.hf = hf

        def forward(self, x):
            out = self.hf(pixel_values=x)
            return out.logits, out.pred_boxes

    return DetrModule


def __getattr__(name):
    # `DetrModule` is a torch class, so it is created on first use
    if name == "DetrModule":
        return _detr_module_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _check_name(family: str, variant: str) -> str:
    if family not in VARIANTS:
        raise ValueError(f"unknown family {family!r}; expected one of {', '.join(VARIANTS)}")
    if variant not in VARIANTS[family]:
        raise ValueError(f"unknown {family} size {variant!r}; expected one of "
                         f"{', '.join(VARIANTS[family])}")
    return f"{family}-{variant}"


def _bundled(family: str, variant: str) -> dict:
    name = _check_name(family, variant)
    text = files("odii").joinpath(f"data/detr/{name}.json").read_text(encoding="utf-8")
    return json.loads(text)


def _flatten(d: dict, prefix: str = "") -> dict:
    out: dict = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


@functools.cache
def _size_keys(family: str) -> tuple[str, ...]:
    """Config keys present in every size of a family whose values differ between sizes."""
    flats = [_flatten(_bundled(family, v)) for v in VARIANTS[family]]
    shared = set.intersection(*(set(f) for f in flats))
    return tuple(sorted(
        k for k in shared if len({json.dumps(f[k]) for f in flats}) > 1))


def _matching_variant(cfg, family: str) -> str | None:
    loaded = _flatten(json.loads(json.dumps(cfg.to_dict(), default=str)))
    for variant in VARIANTS[family]:
        ref = _flatten(_bundled(family, variant))
        if all(loaded.get(k) == ref.get(k) for k in _size_keys(family)):
            return variant
    return None


def _same_architecture(cfg, family: str, variant: str) -> bool:
    """Like an exact match, but ignoring RF-DETR's resolution, which training can change."""
    loaded = _flatten(json.loads(json.dumps(cfg.to_dict(), default=str)))
    ref = _flatten(_bundled(family, variant))
    return all(loaded.get(k) == ref.get(k) for k in _size_keys(family)
               if k != "backbone_config.image_size")


def load_config(family: str, variant: str, num_labels: int | None = None):
    """Bundled transformers config for one model size, without id2label. Needs transformers."""
    from transformers import AutoConfig

    _require_transformers()
    data = _bundled(family, variant)
    if num_labels is not None:
        data["num_labels"] = int(num_labels)
    return AutoConfig.for_model(**data)


def _require_transformers():
    import importlib.util

    if importlib.util.find_spec("transformers") is None:
        raise ImportError(_TRANSFORMERS_HINT)
    import transformers
    from packaging.version import Version

    if Version(transformers.__version__) < Version(_MIN_TRANSFORMERS):
        raise ImportError(f"{_TRANSFORMERS_HINT} (found transformers {transformers.__version__})")
    return transformers


@contextlib.contextmanager
def _quiet_loading():
    """Hide transformers and Hub progress bars and logs while loading, then restore them."""
    from huggingface_hub import utils as hub_utils
    from transformers.utils import logging as hf_logging

    level = hf_logging.get_verbosity()
    bars = hf_logging.is_progress_bar_enabled()
    hub_bars = not hub_utils.are_progress_bars_disabled()
    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
    hub_utils.disable_progress_bars()
    try:
        yield
    finally:
        hf_logging.set_verbosity(level)
        if bars:
            hf_logging.enable_progress_bar()
        if hub_bars:
            hub_utils.enable_progress_bars()


def _locate(weights, name: str) -> tuple[str, object]:
    """Classify `weights` as ("file", Path), ("folder", Path) or ("hub", id) without importing."""
    if weights is None:
        raise ValueError(f"`weights` is required for {name}: pass the Hub ID "
                         f"{HUB_IDS[name]!r} (downloads it), a local folder, or a .pth file.")
    p = Path(weights)
    if p.suffix.lower() in _CHECKPOINT_EXTS:
        if not p.is_file():
            raise FileNotFoundError(f"Weights file not found: {p}")
        return "file", p
    if p.is_dir():
        if not (p / "config.json").is_file():
            raise FileNotFoundError(f"No config.json in {p}; expected a Hugging Face model folder")
        if not any(p.glob("*.safetensors")):
            raise FileNotFoundError(f"No *.safetensors file in {p}")
        return "folder", p
    if p.exists():
        raise ValueError(f"{p} is not a folder or a {'/'.join(_CHECKPOINT_EXTS)} file")
    if _HUB_ID.match(str(weights)):
        return "hub", str(weights)
    raise FileNotFoundError(f"Weights not found: {weights}. Pass the Hub ID {HUB_IDS[name]!r}, "
                            "a local folder, or a .pth file.")


def _check_architecture(cfg, family: str, variant: str, label: str) -> None:
    name = f"{family}-{variant}"
    found = _MODEL_TYPES.get(cfg.model_type)
    if found != family:
        other = _TITLES.get(cfg.model_type, cfg.model_type)
        hint = f"; use a {_TITLES.get(found, found)} name such as '{found}-n'" if found else ""
        raise ValueError(f"{label} is a {other} model, but {name!r} is {_TITLES[family]}{hint}")
    matched = _matching_variant(cfg, family)
    if matched is None:
        if _same_architecture(cfg, family, variant):
            return
        for other in VARIANTS[family]:
            if _same_architecture(cfg, family, other):
                raise ValueError(f"{label} is {_TITLES[family]} size {other!r}, but {name!r} is "
                                 f"size {variant!r}; use {family}-{other} instead")
        raise ValueError(f"{label} does not match any {_TITLES[family]} size")
    if matched != variant:
        raise ValueError(f"{label} is {_TITLES[family]} size {matched!r}, but {name!r} is size "
                         f"{variant!r}; use {family}-{matched} instead")


def _preprocessor_size(kind: str, src) -> int | None:
    if kind == "folder":
        path = Path(src) / "preprocessor_config.json"
        if not path.is_file():
            return None
        text = path.read_text(encoding="utf-8")
    else:
        from huggingface_hub import hf_hub_download

        try:  # a repo without a preprocessor file falls back to the catalogue size
            text = Path(hf_hub_download(src, "preprocessor_config.json")).read_text(
                encoding="utf-8")
        except Exception:  # noqa: BLE001
            return None
    size = json.loads(text).get("size")
    if isinstance(size, dict):
        size = size.get("height")
    return int(size) if size else None


def _positions(cfg, family: str, size: int) -> int:
    """Feature positions the model picks its top queries from."""
    if family == "rfdetr":
        return (size // int(cfg.backbone_config.patch_size)) ** 2
    return sum((size // int(stride)) ** 2 for stride in cfg.feat_strides)


def _label_pairs(cfg) -> tuple[list[int], list[str]]:
    """(logit columns of real classes, their names) from id2label; drops 'N/A' columns."""
    labels = {int(k): str(v) for k, v in cfg.id2label.items()}
    ids = [i for i in sorted(labels) if labels[i] != "N/A"]
    return ids, [labels[i] for i in ids]


def _is_coco(names: list[str]) -> bool:
    def canon(s: str) -> str:
        key = s.lower().replace(" ", "")
        return _COCO_SPELLINGS.get(key, key)

    coco = load_coco_names()
    return len(names) == len(coco) and all(canon(a) == canon(b) for a, b in zip(names, coco))


def _resolve_class_names(names: list[str], n_classes: int, explicit) -> list[str]:
    if explicit is not None:
        resolved = _resolve_names(explicit)
        if len(resolved) != n_classes:
            raise ValueError(f"class_names has {len(resolved)} entries but the model has "
                             f"{n_classes} classes")
        return resolved
    if _is_coco(names):
        return load_coco_names()
    if names and all(re.fullmatch(r"(LABEL|class)_\d+", n) for n in names):
        warnings.warn(f"class_names not given for a {n_classes}-class model; "
                      "using class_0, class_1, ...", stacklevel=3)
        return [f"class_{i}" for i in range(n_classes)]
    return names


def build(family: str, variant: str, *, weights=None, device="auto", class_names=None,
          size=None, dtype: str = "fp32", trust: bool = False, **_):
    name = _check_name(family, variant)
    kind, src = _locate(weights, name)
    import torch  # a missing torch is reported by api.load

    tf = _require_transformers()
    label = str(src)
    with _quiet_loading():
        if kind == "file":
            from ._detr_checkpoints import load_original

            loaded = load_original(src, family, variant, trust=trust)
            model, cfg, pre_size = loaded.model, loaded.model.config, loaded.input_size
            _check_architecture(cfg, family, variant, label)
        else:
            try:
                cfg = tf.AutoConfig.from_pretrained(label, trust_remote_code=False)
                _check_architecture(cfg, family, variant, label)
                model, info = tf.AutoModelForObjectDetection.from_pretrained(
                    label, use_safetensors=True, trust_remote_code=False, dtype=torch.float32,
                    output_loading_info=True)
            except OSError as exc:
                if kind != "hub":
                    raise
                reason = (str(exc).splitlines() or [type(exc).__name__])[0]
                raise FileNotFoundError(
                    f"Could not get the files of {label}: {reason} "
                    "Check your connection, or download the model while online "
                    f"(`hf download {label}`)."
                ) from exc
            # transformers fills missing layers with random values and only logs it
            missing = sorted(k for k in info["missing_keys"]
                             if not k.endswith("num_batches_tracked"))
            if missing:
                raise ValueError(f"{label} is missing {len(missing)} tensors "
                                 f"(e.g. {', '.join(missing[:3])})")
            pre_size = _preprocessor_size(kind, src)
    model.eval()

    if size is None:
        size = pre_size or DEFAULT_SIZES[name]
    if family == "rfdetr":
        bb = cfg.backbone_config
        multiple = int(bb.patch_size) * int(bb.num_windows)
    else:
        multiple = 32
    size = fit_to_stride(size, multiple)
    min_size = multiple
    while _positions(cfg, family, min_size) < cfg.num_queries:
        min_size += multiple
    if size < min_size:
        warnings.warn(f"input size {size} is too small for {name}: its {cfg.num_queries} "
                      f"queries need at least {min_size}; using {min_size}",
                      UserWarning, stacklevel=2)
        size = min_size

    ids, labels = _label_pairs(cfg)
    if kind == "file":
        if loaded.class_ids is not None:
            ids = [int(c) for c in loaded.class_ids]
        labels = (list(loaded.class_names) if loaded.class_names is not None
                  else [f"LABEL_{i}" for i in range(len(ids))])
    names = _resolve_class_names(labels, len(ids), class_names)

    pre = DetrPreprocessor(size, resize="linear" if family == "rfdetr" else "pil",
                           normalize=family == "rfdetr", stride=multiple, min_size=min_size)
    stage = ModelStage(_detr_module_class()(model), input_format=pre.output_format,
                       output_format=INPUT_FORMAT, num_classes=len(ids), dtype=dtype)
    post = DetrPostprocessor(len(ids), class_ids=ids, max_dets=MAX_DETS)
    return Pipeline(pre, stage, post, class_names=names, device=device, dtype=dtype)
