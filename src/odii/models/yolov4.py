"""YOLOv4 (Darknet cfg + .weights): plain resize to cfg size (no letterbox), per-class NMS on CPU."""

from __future__ import annotations

import warnings
from importlib.resources import as_file, files
from pathlib import Path

import numpy as np

from ..detections import Detections
from ..pipeline import Pipeline, _resolve_names, load_coco_names
from ..stages import ModelStage, Postprocessor, PreprocessMeta, Preprocessor
from ..weights import check_weights_path

WEIGHTS_URL = "https://github.com/AlexeyAB/darknet#pre-trained-models"


class StretchResize(Preprocessor):
    """cv2.resize to (width, height), BGR -> RGB, /255, NCHW float. Boxes come back normalised."""

    output_format = "rgb_float01_nchw"

    def __init__(self, width: int, height: int):
        self.width, self.height = width, height

    def __call__(self, image: np.ndarray, device):
        import cv2
        import torch

        h, w = image.shape[:2]
        img = cv2.cvtColor(cv2.resize(image, (self.width, self.height)), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(img.transpose(2, 0, 1)).float().div(255.0).unsqueeze(0).to(device)
        return x, PreprocessMeta((h, w), (self.height, self.width),
                                 (self.width / w, self.height / h))


class DarknetPostprocessor(Postprocessor):
    """Upstream `post_processing`: confidence filter, per-class NMS; normalised boxes scaled
    to the original size and truncated to int; score is box[5]; filter is strict `>`."""

    input_format = "darknet_boxes_confs"

    def __init__(self, truncate: bool = True):
        self.truncate = truncate

    def __call__(self, raw, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        from .._vendor.yolov4 import utils

        preds = utils.post_processing(None, conf, iou, raw)[0]
        h, w = meta.orig_size
        boxes, scores, classes = [], [], []
        for b in preds:
            if float(b[5]) > conf:
                boxes.append([b[0] * w, b[1] * h, b[2] * w, b[3] * h])
                scores.append(float(b[5]))
                classes.append(int(b[6]))
        if not boxes:
            return Detections.empty()
        arr = np.asarray(boxes, dtype=np.float64)
        if self.truncate:
            arr = np.trunc(arr)
        return Detections(arr, scores, classes)


class _DarknetStage(ModelStage):
    def __call__(self, x):
        import torch

        self.module.eval()
        with torch.no_grad():
            return self.module(x)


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


def build(variant: str = "", *, weights=None, device="auto", class_names=None, config=None, **_):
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
                          output_format="darknet_boxes_confs", num_classes=model.num_classes)
    return Pipeline(StretchResize(model.width, model.height), stage, DarknetPostprocessor(),
                    class_names=names, device=device)
