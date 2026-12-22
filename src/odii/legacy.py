"""Deprecated 0.1.x API (`INFERENCE`, `plot_results`, `load_classes`, `load_yaml`) as thin
wrappers over the new API. Removed in a future release; use `odii.load(...)`.

Each old `infer_<model>` method keeps its own old default thresholds; `infer_image`
keeps passing 0.5 / 0.45 to every model, exactly as 0.1.x did.
"""

from __future__ import annotations

import copy
import warnings

import numpy as np

_COLORS = np.array([
    (0.000, 0.447, 0.741),
    (0.850, 0.325, 0.098),
    (0.929, 0.694, 0.125),
    (0.494, 0.184, 0.556),
    (0.466, 0.674, 0.188),
    (0.301, 0.745, 0.933),
    (0.635, 0.078, 0.184),
    (0.300, 0.300, 0.300),
    (0.600, 0.600, 0.600),
    (1.000, 0.000, 0.000),
    (1.000, 0.500, 0.000),
    (0.749, 0.749, 0.000),
    (0.000, 1.000, 0.000),
    (0.000, 0.000, 1.000),
    (0.667, 0.000, 1.000),
    (0.333, 0.333, 0.000),
    (0.333, 0.667, 0.000),
    (0.333, 1.000, 0.000),
    (0.667, 0.333, 0.000),
    (0.667, 0.667, 0.000),
    (0.667, 1.000, 0.000),
    (1.000, 0.333, 0.000),
    (1.000, 0.667, 0.000),
    (1.000, 1.000, 0.000),
    (0.000, 0.333, 0.500),
    (0.000, 0.667, 0.500),
    (0.000, 1.000, 0.500),
    (0.333, 0.000, 0.500),
    (0.333, 0.333, 0.500),
    (0.333, 0.667, 0.500),
    (0.333, 1.000, 0.500),
    (0.667, 0.000, 0.500),
    (0.667, 0.333, 0.500),
    (0.667, 0.667, 0.500),
    (0.667, 1.000, 0.500),
    (1.000, 0.000, 0.500),
    (1.000, 0.333, 0.500),
    (1.000, 0.667, 0.500),
    (1.000, 1.000, 0.500),
    (0.000, 0.333, 1.000),
    (0.000, 0.667, 1.000),
    (0.000, 1.000, 1.000),
    (0.333, 0.000, 1.000),
    (0.333, 0.333, 1.000),
    (0.333, 0.667, 1.000),
    (0.333, 1.000, 1.000),
    (0.667, 0.000, 1.000),
    (0.667, 0.333, 1.000),
    (0.667, 0.667, 1.000),
    (0.667, 1.000, 1.000),
    (1.000, 0.000, 1.000),
    (1.000, 0.333, 1.000),
    (1.000, 0.667, 1.000),
    (0.333, 0.000, 0.000),
    (0.500, 0.000, 0.000),
    (0.667, 0.000, 0.000),
    (0.833, 0.000, 0.000),
    (1.000, 0.000, 0.000),
    (0.000, 0.167, 0.000),
    (0.000, 0.333, 0.000),
    (0.000, 0.500, 0.000),
    (0.000, 0.667, 0.000),
    (0.000, 0.833, 0.000),
    (0.000, 1.000, 0.000),
    (0.000, 0.000, 0.167),
    (0.000, 0.000, 0.333),
    (0.000, 0.000, 0.500),
    (0.000, 0.000, 0.667),
    (0.000, 0.000, 0.833),
    (0.000, 0.000, 1.000),
    (0.000, 0.000, 0.000),
    (0.143, 0.143, 0.143),
    (0.286, 0.286, 0.286),
    (0.429, 0.429, 0.429),
    (0.571, 0.571, 0.571),
    (0.714, 0.714, 0.714),
    (0.857, 0.857, 0.857),
    (0.000, 0.447, 0.741),
    (0.314, 0.717, 0.741),
    (0.500, 0.500, 0.000)
], dtype=np.float32)

_YOLOX = ("yolox_s", "yolox_m", "yolox_l", "yolox_x")
_NAMES = (*_YOLOX, "yolov3", "yolov7", "yolov4", "yolov6")


def _deprecated(what: str, new: str):
    warnings.warn(f"odii.{what} is deprecated and will be removed; use {new}",
                  DeprecationWarning, stacklevel=3)


def load_yaml(path):
    _deprecated("load_yaml", "yaml.safe_load")
    import yaml

    with open(path) as f:
        return yaml.load(f, Loader=yaml.SafeLoader)


def load_classes(path):
    """Loads class labels at 'path'."""
    _deprecated("load_classes", "the `class_names=` argument of odii.load")
    with open(path) as fp:
        return fp.read().splitlines()


def plot_results(results, image_path, class_names, figsize=(10, 10), save=False,
                 save_path="output.jpg"):
    _deprecated("plot_results", "Detections.plot / Detections.save")
    import cv2
    import matplotlib.pyplot as plt
    from matplotlib import patches

    image = cv2.imread(image_path)
    _, ax = plt.subplots(figsize=figsize)
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    for box, score, class_index in zip(results["boxes"], results["scores"], results["classes"]):
        x1, y1, x2, y2 = box
        color = _COLORS[class_index]
        rect = patches.Rectangle((int(x1), int(y1)), int(x2 - x1), int(y2 - y1),
                                 linewidth=2, edgecolor=color, facecolor="none")
        ax.add_patch(rect)
        ax.text(int(x1) + 2, int(y1) - 5, f"{class_names[class_index]} {score:.2f}", fontsize=10,
                color=color, bbox={"facecolor": "white", "alpha": 0.25, "edgecolor": color})
    plt.axis("off")
    if save:
        plt.savefig(save_path, bbox_inches="tight", pad_inches=0)
        plt.close()
    else:
        plt.show()


class INFERENCE:
    """0.1.x wrapper. Models load lazily on the first `infer_*` call, as before."""

    def __init__(self, model_name=None, model_paths=None, device="cpu", classnames=None):
        _deprecated("INFERENCE", "odii.load(...)")
        model_paths = model_paths or {"weights": None, "config": None}
        if model_name not in _NAMES:
            raise ValueError("model_name should be one of yolox, yolov3, yolov7, yolov4, yolov6")
        if model_name in _YOLOX and model_paths.get("weights") is None:
            raise ValueError("weights (.pth) path should not be none")
        if model_name in ("yolov3", "yolov4"):
            if model_paths.get("weights") is None:
                raise ValueError("weights (.weights) path should not be none")
            if model_paths.get("config") is None:
                raise ValueError("config (.cfg) path should not be none")
        if model_name == "yolov7" and model_paths.get("weights") is None:
            raise ValueError("weights (.pt) path should not be none")
        self.model_name = model_name
        self.model_paths = model_paths
        self.device = device
        self.classnames = classnames
        self._pipeline = None
        self.model_loaded = False

    def _load(self):
        if self._pipeline is None:
            import odii

            kw = {"weights": self.model_paths["weights"], "device": self.device}
            if self.model_name in ("yolov3", "yolov4"):
                kw["config"] = self.model_paths["config"]
            if self.model_name in ("yolov6", "yolov7"):  # 0.1.x loaded these pickles without asking
                kw["trust"] = True
            self._pipeline = odii.load(self.model_name.replace("_", "-"), **kw)
            self.model_loaded = True
        return self._pipeline

    def _pipeline_at(self, size):
        """The loaded pipeline, preprocessing at ``size`` for this call only."""
        pipeline = self._load()
        pre = pipeline.pre
        current = pre.size
        square = isinstance(current, int)
        if isinstance(size, int):
            size = (size, size)
        size = (int(size[0]), int(size[1]))
        if size == ((current, current) if square else tuple(current)):
            return pipeline
        new_pre = copy.copy(pre)
        if self.model_name == "yolov3":
            new_pre = type(pre)(size[0])  # it caches a sampling grid per size
        elif self.model_name == "yolov7":
            new_pre.size = size[0]  # 0.1.x used test_size[0] only
        else:
            new_pre.size = size
        pipeline = copy.copy(pipeline)
        pipeline.pre = new_pre
        return pipeline

    def _infer(self, bgr_image, conf, iou, size=None):
        pipeline = self._load() if size is None else self._pipeline_at(size)
        det = pipeline(bgr_image, conf=conf, iou=iou)
        boxes = det.xyxy if self.model_name in _YOLOX else det.xyxy.astype(int)
        result = {"boxes": boxes.tolist(), "scores": det.scores.tolist(),
                  "classes": det.class_ids.tolist()}
        self._result = result
        return result

    def infer_yolox(self, bgr_image, test_size=(640, 640), num_classes=80,
                    conf_threshold=0.25, nms_threshold=0.45) -> dict:
        if num_classes != 80:
            warnings.warn(f"infer_yolox ignores num_classes={num_classes}: the class count "
                          "comes from the loaded model (use odii.load(..., exp=...) for a "
                          "custom one)", stacklevel=2)
        return self._infer(bgr_image, conf_threshold, nms_threshold, test_size)

    def infer_yolov3(self, bgr_image, test_size=(416, 416), conf_threshold=0.25,
                     nms_threshold=0.45) -> dict:
        return self._infer(bgr_image, conf_threshold, nms_threshold, test_size[0])

    def infer_yolov7(self, bgr_image, test_size=(640, 640), conf_threshold=0.5,
                     nms_threshold=0.2) -> dict:
        return self._infer(bgr_image, conf_threshold, nms_threshold, test_size[0])

    def infer_yolov4(self, bgr_image, conf_threshold=0.5, nms_threshold=0.2) -> dict:
        return self._infer(bgr_image, conf_threshold, nms_threshold)

    def infer_yolov6(self, bgr_image, conf_threshold=0.5, nms_threshold=0.2, img_size=640) -> dict:
        return self._infer(bgr_image, conf_threshold, nms_threshold, img_size)

    def infer_image(self, image_path, confidence_threshold=0.5, nms_threshold=0.45) -> dict:
        import cv2

        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        self._image_path = image_path
        method = "infer_yolox" if self.model_name in _YOLOX else f"infer_{self.model_name}"
        return getattr(self, method)(image, conf_threshold=confidence_threshold,
                                     nms_threshold=nms_threshold)

    def visualize_predictions(self, save=False, save_path="output.jpg") -> None:
        names = self.classnames
        if names is None:
            from .pipeline import load_coco_names

            names = load_coco_names()
        plot_results(self._result, self._image_path, names, save=save, save_path=save_path)
