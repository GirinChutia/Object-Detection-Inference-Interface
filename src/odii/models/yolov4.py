"""YOLOv4 (Darknet cfg + .weights): plain resize to cfg size (no letterbox), per-class NMS on CPU."""

from __future__ import annotations

import sys
import warnings
from importlib.resources import as_file, files
from pathlib import Path

import cv2
import numpy as np

from .._kernels import batched_nms
from ..detections import Detections
from ..pipeline import Pipeline, _resolve_names, load_coco_names
from ..stages import ModelStage, Postprocessor, PreprocessMeta, Preprocessor
from ..weights import check_weights_path

WEIGHTS_URL = "https://github.com/AlexeyAB/darknet#pre-trained-models"


class StretchResize(Preprocessor):
    """cv2.resize to (width, height), BGR -> RGB, /255, NCHW float. Boxes come back normalised."""

    output_format = "rgb_float01_nchw"
    fixed_size = True

    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.size = (height, width)

    def _fill_one(self, image: np.ndarray, dst: np.ndarray) -> PreprocessMeta:
        h, w = image.shape[:2]
        resized = (
            cv2.resize(image, (self.width, self.height))
            if (w, h) != (self.width, self.height)
            else image
        )
        dst[:] = resized[:, :, ::-1].transpose(2, 0, 1)
        return PreprocessMeta(
            (h, w), (self.height, self.width), (self.width / w, self.height / h)
        )

    def __call__(self, image: np.ndarray, device=None) -> tuple[np.ndarray, PreprocessMeta]:
        out = np.empty((1, 3, self.height, self.width), dtype=np.float32)
        meta = self._fill_one(image, out[0])
        out /= 255.0
        return out, meta

    def pre_batch(self, images, device=None) -> tuple[np.ndarray, list[PreprocessMeta]]:
        imgs = list(images)
        if not imgs:
            return np.empty((0, 3, self.height, self.width), dtype=np.float32), []
        batch = np.empty((len(imgs), 3, self.height, self.width), dtype=np.float32)
        metas: list[PreprocessMeta] = []
        for i, image in enumerate(imgs):
            metas.append(self._fill_one(image, batch[i]))
        batch /= 255.0
        return batch, metas


class DarknetPostprocessor(Postprocessor):
    """Upstream `post_processing`: confidence filter, per-class NMS; normalised boxes scaled
    to the original size and truncated to int; score is box[5]; filter is strict `>`."""

    input_format = "darknet_boxes_confs"

    def __init__(self, truncate: bool = True):
        self.truncate = truncate

    def _post_single(
        self, box_array, confs, i: int, meta: PreprocessMeta, conf: float, iou: float
    ) -> Detections:
        torch = sys.modules.get("torch")
        if torch is not None and isinstance(box_array, torch.Tensor) and isinstance(confs, torch.Tensor):
            boxes_i = box_array[i, :, 0]
            confs_i = confs[i]
            if boxes_i.shape[0] == 0:
                return Detections.empty()
            max_conf, max_id = confs_i.max(dim=1)
            keep = max_conf > conf
            if not bool(keep.any()):
                return Detections.empty()
            boxes_np = boxes_i[keep].float().cpu().numpy()
            scores_np = max_conf[keep].float().cpu().numpy()
            cls_np = max_id[keep].cpu().numpy()
        else:
            boxes_i = np.asarray(box_array[i, :, 0], dtype=np.float32)
            confs_i = np.asarray(confs[i], dtype=np.float32)
            if boxes_i.shape[0] == 0:
                return Detections.empty()
            max_id = confs_i.argmax(axis=1)
            max_conf = confs_i[np.arange(confs_i.shape[0]), max_id]
            keep = max_conf > conf
            if not np.any(keep):
                return Detections.empty()
            boxes_np = boxes_i[keep]
            scores_np = max_conf[keep]
            cls_np = max_id[keep]

        idx = batched_nms(boxes_np, scores_np, cls_np, iou)
        # Preserve upstream per-class ordering: (class_id ASC, score DESC)
        idx = idx[np.argsort(cls_np[idx], kind="stable")]

        h, w = meta.orig_size
        arr = boxes_np[idx].astype(np.float64, copy=True)
        arr[:, [0, 2]] *= w
        arr[:, [1, 3]] *= h
        if self.truncate:
            arr = np.trunc(arr)
        return Detections(arr, scores_np[idx], cls_np[idx])

    def __call__(self, raw, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        return self._post_single(raw[0], raw[1], 0, meta, conf, iou)

    def post_batch(
        self, raw, metas: list[PreprocessMeta], conf: float, iou: float
    ) -> list[Detections]:
        box_array, confs = raw[0], raw[1]
        return [
            self._post_single(box_array, confs, i, meta, conf, iou)
            for i, meta in enumerate(metas)
        ]


class _DarknetStage(ModelStage):
    """Inherits ModelStage inference_mode(), device transfer, and dtype autocast handling."""


def _bundled_cfg(name: str):
    return as_file(files("odii").joinpath(f"data/cfg/{name}.cfg"))


def darknet_names(class_names, num_classes):
    if class_names is None:
        if num_classes == 80:
            return load_coco_names()
        warnings.warn(f"class_names not given for a {num_classes}-class model; "
                      "using class_0, class_1, ...", stacklevel=4)
        return [f"class_{i}" for i in range(num_classes)]
    names = _resolve_names(class_names)
    if len(names) != num_classes:
        raise ValueError(f"class_names has {len(names)} entries but the cfg defines {num_classes} classes")
    return names


def build(variant: str = "", *, weights=None, device="auto", class_names=None, config=None,
          dtype: str = "fp32", **_):
    from .._vendor.yolov4.darknet2pytorch import Darknet

    p = check_weights_path(weights, ".weights", WEIGHTS_URL)
    if config is not None:
        cfg_path = Path(config)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Darknet cfg not found: {cfg_path}")
        model = Darknet(str(cfg_path))
    else:
        with _bundled_cfg("yolov4") as f:
            model = Darknet(str(f))
    names = darknet_names(class_names, model.num_classes)
    model.load_weights(str(p))
    stage = _DarknetStage(model, input_format="rgb_float01_nchw",
                          output_format="darknet_boxes_confs", num_classes=model.num_classes,
                          dtype=dtype)
    return Pipeline(StretchResize(model.width, model.height), stage, DarknetPostprocessor(),
                    class_names=names, device=device, dtype=dtype)
