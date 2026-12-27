"""torchvision Faster R-CNN with a ResNet-50 or MobileNetV3-Large FPN backbone.

Preprocessing and postprocessing are NumPy, and this module imports without torch or
torchvision. The model code is imported in `build`.

The rules that recognise a state dict take tensors or their shapes, so `identify` uses the
same ones without PyTorch.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np

from .._kernels import batched_nms
from ..detections import Detections
from ..pipeline import Pipeline, _resolve_names, load_coco_names
from ..stages import ModelStage, Postprocessor, PreprocessMeta, Preprocessor
from ..weights import check_weights_path, load_checkpoint
from ._catalog import FASTERRCNN_VARIANTS as VARIANTS
from ._catalog import FASTERRCNN_WEIGHTS_URL as WEIGHTS_URL
from ._detr_checkpoints import COCO_IDS, _arg
from .detr import _bgr_to_rgb

INPUT_FORMAT = "fasterrcnn_scores_boxes"
MAX_DETS = 100
_COCO_ROWS = 91  # background and the 90 COCO category ids, 10 of them unused
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_ANCHORS = {"r50": 3, "r50v2": 3, "mobilenet": 15}  # per feature map position
_MOBILENETS = ("mobilenet", "mobilenet-320")
_CLASS_HEAD = "roi_heads.box_predictor.cls_score.weight"
_ANCHOR_HEAD = "rpn.head.cls_logits.weight"


class ShortestEdgeResize(Preprocessor):
    """torchvision's detection transform: scale the shorter side to `size`, keeping the aspect.

    The longer side stays within `max_size`. The output is RGB NCHW float32, ImageNet
    normalized, with zeros on the right and bottom up to a multiple of `stride`.
    """

    output_format = "rgb_imagenet_nchw"
    fixed_size = False

    def __init__(self, size: int = 800, max_size: int = 1333, stride: int = 32):
        self._base_size, self._base_max_size = size, max_size
        self.size = size
        self.stride = stride

    @property
    def size(self) -> int:
        """Length of the shorter side. Setting it scales `max_size` by the same factor."""
        return self._size

    @size.setter
    def size(self, value: int) -> None:
        if not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"size is the length of the shorter side, a positive int; got {value!r}")
        self._size = int(value)

    @property
    def max_size(self) -> float:
        return self._base_max_size * self.size / self._base_size

    def resized_shape(self, height: int, width: int) -> tuple[int, int]:
        """The (height, width) of an image after the resize, before padding."""
        scale = min(self.size / min(height, width), self.max_size / max(height, width))
        return max(1, math.floor(height * scale)), max(1, math.floor(width * scale))

    def __call__(self, image: np.ndarray, device=None) -> tuple[np.ndarray, PreprocessMeta]:
        h, w = image.shape[:2]
        new_h, new_w = self.resized_shape(h, w)
        rgb = _bgr_to_rgb(image).astype(np.float32) / 255.0
        if (new_h, new_w) != (h, w):
            rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_h = math.ceil(new_h / self.stride) * self.stride
        pad_w = math.ceil(new_w / self.stride) * self.stride
        out = np.zeros((1, 3, pad_h, pad_w), dtype=np.float32)
        out[0, :, :new_h, :new_w] = ((rgb - _MEAN) / _STD).transpose(2, 0, 1)
        return out, PreprocessMeta((h, w), (pad_h, pad_w), (new_w / w, new_h / h))


def _to_numpy(x) -> np.ndarray:
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(x, torch.Tensor):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


class FasterRCNNPostprocessor(Postprocessor):
    """Score filter, per-class NMS and the best `max_dets`, as torchvision's RoI heads do.

    `raw` is (scores [B, K, C], boxes [B, K, C, 4]) for K proposals, with boxes in input
    pixels, clipped to the real image. Column 0 of C is background. `class_ids` lists the
    columns that are real classes, in output order; None means 1..num_classes. Class ids are
    renumbered 0..num_classes-1.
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

    def _post_single(self, scores, boxes, meta: PreprocessMeta, conf: float,
                     iou: float) -> Detections:
        columns = np.asarray(
            range(1, self.num_classes + 1) if self.class_ids is None else self.class_ids
        )
        scores = scores[:, columns]
        # rejected proposals score 0, and NaN fails both comparisons
        proposal, cls = np.nonzero((scores >= conf) & (scores > 0))
        scores = scores[proposal, cls]
        boxes = boxes[proposal, columns[cls]]
        big = ((boxes[:, 2:] - boxes[:, :2]) >= 1e-2).all(axis=1)
        scores, boxes, cls = scores[big], boxes[big], cls[big]
        if not len(scores):
            return Detections.empty()
        keep = batched_nms(boxes, scores, cls, iou)[: self.max_dets]
        boxes = boxes[keep]
        h, w = meta.orig_size
        rx, ry = meta.ratio
        boxes[:, 0::2] = np.clip(boxes[:, 0::2] / rx, 0, w)
        boxes[:, 1::2] = np.clip(boxes[:, 1::2] / ry, 0, h)
        return Detections(boxes, scores[keep], cls[keep].astype(np.int64))

    def __call__(self, raw, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        scores, boxes = raw
        return self._post_single(_to_numpy(scores[0]), _to_numpy(boxes[0]), meta, conf, iou)

    def post_batch(self, raw, metas: list[PreprocessMeta], conf: float,
                   iou: float) -> list[Detections]:
        scores, boxes = (_to_numpy(x) for x in raw)
        return [self._post_single(scores[i], boxes[i], meta, conf, iou)
                for i, meta in enumerate(metas)]


# -- what a state dict is ---------------------------------------------------------------------


def find_state_dict(doc) -> dict:
    """The weights in a checkpoint: a bare state dict, or one under a usual key."""
    if not isinstance(doc, dict):
        return {}
    for key in ("model", "state_dict", "model_state_dict"):
        if isinstance(doc.get(key), dict):
            doc = doc[key]
            break
    # DataParallel adds "module." and Lightning modules usually add "model."
    return {str(k).removeprefix("module.").removeprefix("model."): v
            for k, v in doc.items() if hasattr(v, "shape")}


def is_torchvision_detector(state) -> bool:
    return any(k.startswith(("roi_heads.", "head.classification_head.")) for k in state)


def whole_model_message(name: str) -> str:
    return (f"{name} holds a whole torchvision model, not its weights. Save the weights with "
            "torch.save(model.state_dict(), path) and load that file.")


def _other_architecture(state) -> str | None:
    # Mask R-CNN has every Faster R-CNN weight, so it is checked first
    if any(k.startswith("roi_heads.mask_") for k in state):
        return "Mask R-CNN"
    if any(k.startswith("roi_heads.keypoint_") for k in state):
        return "Keypoint R-CNN"
    if any(k.startswith("roi_heads.") for k in state):
        return None
    if any(k.startswith("head.regression_head.bbox_ctrness.") for k in state):
        return "FCOS"
    if any(k.startswith("head.classification_head.module_list.") for k in state):
        return "SSD"
    if any(k.startswith("head.classification_head.") for k in state):
        return "RetinaNet"
    return None


def _backbone(state) -> str | None:
    """"r50", "r50v2" or "mobilenet" (either size of it); None for any other network."""
    if ("backbone.body.layer1.0.conv3.weight" in state
            and "backbone.body.layer3.5.conv3.weight" in state
            and "backbone.body.layer3.6.conv3.weight" not in state):
        if "roi_heads.box_head.fc6.weight" in state:
            return "r50"
        return "r50v2" if "roi_heads.box_head.0.0.weight" in state else None
    last = state.get("backbone.body.16.0.weight")  # only the large MobileNetV3 is this deep
    if last is not None and tuple(last.shape) == (960, 160, 1, 1):
        return "mobilenet"
    return None


def inspect_weights(state, name: str) -> str:
    """"r50", "r50v2" or "mobilenet" for a state dict ODII can load; ValueError otherwise."""
    other = _other_architecture(state)
    if other is not None:
        raise ValueError(f"{name} is a {other} model. Of torchvision's detectors, ODII loads "
                         "Faster R-CNN only.")
    if _CLASS_HEAD not in state or _ANCHOR_HEAD not in state:
        raise ValueError(f"{name} is not a torchvision Faster R-CNN checkpoint.")
    found = _backbone(state)
    if found is None:
        raise ValueError(f"{name} is a Faster R-CNN with a backbone or head ODII doesn't have. "
                         "It loads ResNet-50 FPN, ResNet-50 FPN v2 and MobileNetV3-Large FPN.")
    anchors = state[_ANCHOR_HEAD].shape[0]
    if anchors != _ANCHORS[found]:
        raise ValueError(f"{name} has {anchors} anchors per position, but torchvision's model "
                         f"has {_ANCHORS[found]}. Custom anchors aren't supported.")
    return found


def _trained_variant(args) -> str | None:
    """The variant that torchvision's references/detection script records in `args.model`."""
    model = _arg(args, "model")
    return next((v for v, spec in VARIANTS.items() if spec["builder"] == model), None)


def variant_of(found: str, args, filename: str) -> str:
    """The variant for `inspect_weights`' answer.

    The two MobileNet models have the same weights, so the training arguments or else the
    file name decide between them.
    """
    if found != "mobilenet":
        return found
    trained = _trained_variant(args)
    if trained in _MOBILENETS:
        return trained
    named_320 = re.search(r"(large|mobilenet)[-_]?320", filename.lower())
    return "mobilenet-320" if named_320 else "mobilenet"


def class_count(rows: int) -> int:
    """Real classes of a class head with `rows` rows, one of which is background."""
    return len(COCO_IDS) if rows == _COCO_ROWS else rows - 1


# -- loading ----------------------------------------------------------------------------------


def _check_variant(state, variant: str, args, name: str) -> None:
    found = inspect_weights(state, name)
    if found == "mobilenet" and variant in _MOBILENETS:
        trained = _trained_variant(args)
        fits = trained if trained in _MOBILENETS else variant
    else:
        fits = variant_of(found, args, name)
    if fits != variant:
        raise ValueError(f"{name} does not fit fasterrcnn-{variant}, but it does fit "
                         f"fasterrcnn-{fits}. Load it with the name fasterrcnn-{fits}.")


def _classes(rows: int, class_names) -> tuple[list[int], list[str]]:
    """(class head columns of the real classes, their names)."""
    if isinstance(class_names, (str, Path)):
        class_names = _resolve_names(class_names)
    names = None if class_names is None else list(class_names)
    if rows == _COCO_ROWS and names is not None and len(names) == rows - 1:
        return list(range(1, rows)), names
    ids = list(COCO_IDS) if rows == _COCO_ROWS else list(range(1, rows))
    if names is None:
        if len(ids) == len(COCO_IDS):
            names = load_coco_names()
        else:
            warnings.warn(f"class_names not given for a {len(ids)}-class model; "
                          "using class_0, class_1, ...", stacklevel=3)
            names = [f"class_{i}" for i in range(len(ids))]
    if len(names) != len(ids):
        raise ValueError(f"class_names has {len(names)} entries but the model has "
                         f"num_classes={len(ids)}")
    return ids, names


def _runs_with_zero_eps(state, args) -> bool:
    """Whether a ResNet-50 (v1) file holds the COCO weights, or was fine-tuned from them.

    torchvision runs those with frozen batch norm, which has no `num_batches_tracked`, and
    eps = 0. A references/detection run without `--weights` did not start from them.
    """
    if any(k.endswith("num_batches_tracked") for k in state):
        return False
    references = _arg(args, "weights_backbone") is not None
    return not (references and not _arg(args, "weights"))


def build(variant: str = "r50", *, weights=None, device="auto", class_names=None,
          size: int | None = None, dtype: str = "fp32", trust: bool = False,
          fixed_size: bool | None = None, **_):
    if variant not in VARIANTS:
        raise ValueError(f"unknown Faster R-CNN variant {variant!r}; expected one of "
                         f"{', '.join(VARIANTS)}")
    if fixed_size:
        raise ValueError(f"fasterrcnn-{variant} takes variable-size input; fixed_size=True "
                         "doesn't apply to it.")
    spec = VARIANTS[variant]
    p = check_weights_path(weights, (".pth", ".pt", ".ckpt"), WEIGHTS_URL + spec["file"])

    import torch  # a missing torch is reported by api.load

    ckpt = load_checkpoint(p, trust=trust, safe_globals=(argparse.Namespace,))
    values = [ckpt, *(ckpt.values() if isinstance(ckpt, dict) else ())]
    if any(isinstance(v, torch.nn.Module) for v in values):
        raise ValueError(whole_model_message(p.name))
    state = find_state_dict(ckpt)
    args = ckpt.get("args", ckpt.get("hyper_parameters")) if isinstance(ckpt, dict) else None
    _check_variant(state, variant, args, p.name)
    rows = int(state[_CLASS_HEAD].shape[0])
    if rows < 2:
        raise ValueError(f"{p.name} has no classes besides the background.")
    ids, names = _classes(rows, class_names)

    from torchvision.models import detection

    from ._fasterrcnn_net import FasterRCNNNet

    # both None: torchvision downloads backbone weights unless told not to
    model = getattr(detection, spec["builder"])(weights=None, weights_backbone=None,
                                                num_classes=rows)
    model.load_state_dict(state)
    if variant == "r50" and _runs_with_zero_eps(state, args):
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.eps = 0.0
    model.eval()

    pre = ShortestEdgeResize(spec["size"], spec["max_size"])
    if size is not None:
        pre.size = size
    stage = ModelStage(FasterRCNNNet(model), input_format=pre.output_format,
                       output_format=INPUT_FORMAT, num_classes=len(ids), dtype=dtype)
    post = FasterRCNNPostprocessor(len(ids), class_ids=ids)
    return Pipeline(pre, stage, post, class_names=names, device=device, dtype=dtype)
