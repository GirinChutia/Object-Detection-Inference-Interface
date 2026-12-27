"""YOLOX: ValTransform preprocessing, vendored model, vendored `postprocess` (class-agnostic NMS)."""

from __future__ import annotations

import importlib.util
import itertools
import sys
import warnings
from importlib.resources import as_file, files
from pathlib import Path

import cv2
import numpy as np

from .._kernels import nms
from ..detections import Detections
from ..pipeline import Pipeline, load_coco_names
from ..pre.letterbox import fit_to_stride
from ..stages import ModelStage, Postprocessor, PreprocessMeta, Preprocessor
from ..weights import check_weights_path, load_checkpoint, module_aliases

_VENDOR = "odii._vendor.yolox"
_counter = itertools.count()
WEIGHTS_URL = "https://github.com/Megvii-BaseDetection/YOLOX#benchmark"


class YoloxPreprocessor(Preprocessor):
    """Upstream `ValTransform(legacy=False)`: top-left aligned resize + 114 padding, BGR 0-255."""

    output_format = "yolox_bgr255_nchw"
    fixed_size = True
    stride = 32

    def __init__(self, size: int | tuple[int, int] = 640):
        self.size = size

    @property
    def size(self) -> tuple[int, int]:
        return self._size

    @size.setter
    def size(self, value: int | tuple[int, int]) -> None:
        h, w = value if isinstance(value, (tuple, list)) else (value, value)
        self._size = (fit_to_stride(h, self.stride), fit_to_stride(w, self.stride))

    def _fill_one(
        self, image: np.ndarray, dst: np.ndarray, padded: np.ndarray
    ) -> PreprocessMeta:
        h, w = image.shape[:2]
        in_h, in_w = self.size
        ratio = min(in_h / h, in_w / w)
        nh, nw = int(h * ratio), int(w * ratio)
        scale = (ratio, ratio)
        if min(nh, nw) < 1:
            # a side that rounds to 0 px stays 1 px, and its boxes map back with the real ratio
            nh, nw = max(nh, 1), max(nw, 1)
            scale = (nw / w, nh / h)
        resized = (
            cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
            if (nw, nh) != (w, h)
            else image
        )
        padded[:nh, :nw] = resized
        if nh < in_h:
            padded[nh:, :] = 114
        if nw < in_w:
            padded[:nh, nw:] = 114
        dst[:] = padded.transpose(2, 0, 1)
        return PreprocessMeta((h, w), self.size, scale)

    def __call__(self, image: np.ndarray, device=None) -> tuple[np.ndarray, PreprocessMeta]:
        in_h, in_w = self.size
        padded = np.empty((in_h, in_w, 3), dtype=np.uint8)
        out = np.empty((1, 3, in_h, in_w), dtype=np.float32)
        meta = self._fill_one(image, out[0], padded)
        return out, meta

    def pre_batch(self, images, device=None) -> tuple[np.ndarray, list[PreprocessMeta]]:
        imgs = list(images)
        in_h, in_w = self.size
        if not imgs:
            return np.empty((0, 3, in_h, in_w), dtype=np.float32), []
        padded = np.empty((in_h, in_w, 3), dtype=np.uint8)
        batch = np.empty((len(imgs), 3, in_h, in_w), dtype=np.float32)
        metas: list[PreprocessMeta] = []
        for i, image in enumerate(imgs):
            metas.append(self._fill_one(image, batch[i], padded))
        return batch, metas


class YoloxPostprocessor(Postprocessor):
    input_format = "yolox_decoded_xywh_obj_cls"

    def __init__(self, num_classes: int = 80):
        self.num_classes = num_classes

    def _post_single(self, pred, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        if pred.shape[0] == 0:
            return Detections.empty()

        torch = sys.modules.get("torch")
        if torch is not None and isinstance(pred, torch.Tensor):
            class_conf, class_pred = pred[:, 5 : 5 + self.num_classes].max(dim=1)
            scores = pred[:, 4] * class_conf
            keep = scores >= conf
            if not bool(keep.any()):
                return Detections.empty()
            boxes_np = pred[keep, :4].float().cpu().numpy()
            scores_np = scores[keep].float().cpu().numpy()
            cls_np = class_pred[keep].cpu().numpy()
        else:
            pred_arr = np.asarray(pred, dtype=np.float32)
            cls_scores = pred_arr[:, 5 : 5 + self.num_classes]
            cls_all = cls_scores.argmax(axis=1)
            class_conf = cls_scores[np.arange(pred_arr.shape[0]), cls_all]
            scores_all = pred_arr[:, 4] * class_conf
            keep = scores_all >= conf
            if not np.any(keep):
                return Detections.empty()
            boxes_np = pred_arr[keep, :4]
            scores_np = scores_all[keep]
            cls_np = cls_all[keep]

        xy, half_wh = boxes_np[:, :2], boxes_np[:, 2:4] * 0.5
        xyxy = np.concatenate([xy - half_wh, xy + half_wh], axis=1)
        idx = nms(xyxy, scores_np, iou)
        rx, ry = meta.ratio
        boxes = xyxy[idx]
        boxes[:, [0, 2]] /= rx
        boxes[:, [1, 3]] /= ry
        h, w = meta.orig_size
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        return Detections(boxes, scores_np[idx], cls_np[idx])

    def __call__(self, raw, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        return self._post_single(raw[0], meta, conf, iou)

    def post_batch(
        self, raw, metas: list[PreprocessMeta], conf: float, iou: float
    ) -> list[Detections]:
        return [self._post_single(raw[i], meta, conf, iou) for i, meta in enumerate(metas)]


def load_exp_file(path):
    """Import a YOLOX experiment file without touching sys.path.

    Experiment files do `from yolox.exp import Exp`, so `yolox` is aliased to the vendored
    package for the duration of the import only.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"YOLOX experiment file not found: {path}")
    importlib.import_module(f"{_VENDOR}.exp")
    spec = importlib.util.spec_from_file_location(f"_odii_yolox_exp_{next(_counter)}", path)
    mod = importlib.util.module_from_spec(spec)
    with module_aliases({"yolox": _VENDOR}):
        spec.loader.exec_module(mod)
    if not hasattr(mod, "Exp"):
        raise ImportError(f"{path} doesn't contain a class named 'Exp'")
    return mod.Exp()


def _fit_standard_size(state, variant: str, name: str) -> int:
    """The number of classes in a file of a standard size; other sizes need their own exp file."""
    from .identify import yolox_variant

    found = yolox_variant({k: tuple(v.shape) for k, v in state.items()})
    if found is None:
        raise ValueError(f"{name} is not a standard YOLOX size (s, m, l or x). Pass the "
                         "experiment file you trained it with as exp= (or --exp).")
    if found != variant:
        raise ValueError(f"{name} does not fit yolox-{variant}, but it does fit yolox-{found}. "
                         f"Load it with the name yolox-{found}.")
    return int(state["head.cls_preds.0.weight"].shape[0])


def build(variant: str = "s", *, weights=None, device="auto", class_names=None, exp=None,
          size: int | None = None, dtype: str = "fp32", trust: bool = False, **_):
    p = check_weights_path(weights, ".pth", WEIGHTS_URL)
    ckpt = load_checkpoint(p, trust=trust)
    state = ckpt.get("model") if isinstance(ckpt, dict) else None
    if not isinstance(state, dict) or "head.cls_preds.0.weight" not in state:
        raise ValueError(f"{p.name} is not a YOLOX checkpoint.")
    if exp is None:
        with as_file(files("odii").joinpath(f"data/yolox_exps/yolox_{variant}.py")) as f:
            exp_obj = load_exp_file(f)
        exp_obj.num_classes = _fit_standard_size(state, variant, p.name)
        size = size or 640
    else:
        exp_obj = load_exp_file(exp)
        size = size or tuple(exp_obj.test_size)
    num_classes = int(exp_obj.num_classes)

    names = class_names
    if names is None:
        if num_classes == 80:
            names = load_coco_names()
        else:
            warnings.warn(f"class_names not given for a {num_classes}-class model; "
                          "using class_0, class_1, ...", stacklevel=3)
            names = [f"class_{i}" for i in range(num_classes)]
    elif isinstance(names, (str, Path)):
        from ..pipeline import _resolve_names

        names = _resolve_names(names)
    if len(names) != num_classes:
        raise ValueError(f"class_names has {len(names)} entries but the model has "
                         f"num_classes={num_classes}")

    with module_aliases({"yolox": _VENDOR}):  # upstream's nano file imports it in get_model
        model = exp_obj.get_model()
    model.load_state_dict(state)
    stage = ModelStage(model, input_format="yolox_bgr255_nchw",
                       output_format="yolox_decoded_xywh_obj_cls", num_classes=num_classes,
                       dtype=dtype)
    return Pipeline(YoloxPreprocessor(size), stage, YoloxPostprocessor(num_classes),
                    class_names=names, device=device, dtype=dtype)
