"""YOLOX: ValTransform preprocessing, vendored model, vendored `postprocess` (class-agnostic NMS)."""

from __future__ import annotations

import importlib.util
import itertools
import warnings
from importlib.resources import as_file, files
from pathlib import Path

import numpy as np

from ..detections import Detections
from ..pipeline import Pipeline, load_coco_names
from ..stages import ModelStage, Postprocessor, PreprocessMeta, Preprocessor
from ..weights import check_weights_path, load_checkpoint, module_aliases

_VENDOR = "odii._vendor.yolox"
_counter = itertools.count()
WEIGHTS_URL = "https://github.com/Megvii-BaseDetection/YOLOX#benchmark"


class YoloxPreprocessor(Preprocessor):
    """Upstream `ValTransform(legacy=False)`: top-left aligned resize + 114 padding, BGR 0-255."""

    output_format = "yolox_bgr255_nchw"

    def __init__(self, size: int = 640):
        self.size = (size, size)

    def __call__(self, image: np.ndarray, device):
        import torch

        from .._vendor.yolox.data.data_augment import ValTransform

        h, w = image.shape[:2]
        ratio = min(self.size[0] / h, self.size[1] / w)
        arr, _ = ValTransform(legacy=False)(image, None, self.size)
        x = torch.from_numpy(arr).unsqueeze(0).float().to(device)
        return x, PreprocessMeta((h, w), self.size, (ratio, ratio))


class YoloxPostprocessor(Postprocessor):
    input_format = "yolox_decoded_xywh_obj_cls"

    def __init__(self, num_classes: int = 80):
        self.num_classes = num_classes

    def __call__(self, raw, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        from .._vendor.yolox.utils import postprocess

        out = postprocess(raw, self.num_classes, conf, iou, class_agnostic=True)[0]
        if out is None:
            return Detections.empty()
        out = out.cpu()
        boxes = out[:, :4] / meta.ratio[0]
        classes = out[:, 6]
        scores = out[:, 4] * out[:, 5]
        keep = scores >= conf
        return Detections(boxes[keep].numpy(), scores[keep].numpy(), classes[keep].numpy())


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


def build(variant: str = "s", *, weights=None, device="auto", class_names=None, exp=None,
          size: int = 640, **_):
    p = check_weights_path(weights, ".pth", WEIGHTS_URL)
    if exp is None:
        with as_file(files("odii").joinpath(f"data/yolox_exps/yolox_{variant}.py")) as f:
            exp_obj = load_exp_file(f)
    else:
        exp_obj = load_exp_file(exp)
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
        raise ValueError(f"class_names has {len(names)} entries but the YOLOX experiment "
                         f"has num_classes={num_classes}; pass exp= for a custom model")

    model = exp_obj.get_model()
    ckpt = load_checkpoint(p)
    model.load_state_dict(ckpt["model"])
    stage = ModelStage(model, input_format="yolox_bgr255_nchw",
                       output_format="yolox_decoded_xywh_obj_cls", num_classes=num_classes)
    return Pipeline(YoloxPreprocessor(size), stage, YoloxPostprocessor(num_classes),
                    class_names=names, device=device)
