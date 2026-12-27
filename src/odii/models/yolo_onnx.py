"""Load a YOLO-style detection model straight from an ``.onnx`` file.

Three output layouts are recognised:

- ``(B, N, 5+C)``: centre boxes, objectness, class scores (YOLOv5, YOLOv7)
- ``(B, 4+C, N)``: centre boxes and class scores (YOLOv8, YOLOv9, YOLO11)
- ``(B, N, 6)``: corner boxes, score, class, already de-duplicated (YOLOv10, YOLO26)

The input must be RGB, scaled to 0-1, letterboxed to a square. Nothing here
runs code from the file, and neither PyTorch nor Ultralytics is needed.
"""

from __future__ import annotations

import ast
import warnings
from pathlib import Path

import numpy as np

from ..detections import Detections
from ..pipeline import Pipeline, _resolve_names
from ..post.yolo_nms import YoloNMS
from ..pre.letterbox import Letterbox, fit_to_stride
from ..runtime.onnx import OnnxStage
from ..stages import PreprocessMeta


class _Stage(OnnxStage):
    """Runs a model exported with a batch size of 1 once per image."""

    fixed_batch = False

    def __call__(self, x):
        if not self.fixed_batch or len(x) == 1:
            return super().__call__(x)
        run = super().__call__
        return np.concatenate([run(x[i : i + 1]) for i in range(len(x))])


class _AnchorlessNMS(YoloNMS):
    """``(B, 4+C, N)``: transpose and add an objectness of 1, then the usual NMS."""

    input_format = None

    @staticmethod
    def _rows(pred):
        pred = np.asarray(pred, dtype=np.float32).T
        ones = np.ones((len(pred), 1), dtype=np.float32)
        return np.concatenate([pred[:, :4], ones, pred[:, 4:]], axis=1)

    def __call__(self, raw, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        return self._post_single(self._rows(raw[0]), meta, conf, iou)

    def post_batch(self, raw, metas, conf: float, iou: float) -> list[Detections]:
        return [self._post_single(self._rows(raw[i]), m, conf, iou) for i, m in enumerate(metas)]


class _EndToEnd(YoloNMS):
    """``(B, N, 6)``: the model has removed duplicates itself, so ``iou`` is not used."""

    input_format = None

    def _post_single(self, pred, meta: PreprocessMeta, conf: float, iou: float) -> Detections:
        pred = np.asarray(pred, dtype=np.float32)
        pred = pred[pred[:, 4] >= conf]
        boxes = pred[:, :4].copy()
        h, w = meta.orig_size
        boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - meta.pad[0]) / meta.ratio[0]).clip(0, w)
        boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - meta.pad[1]) / meta.ratio[1]).clip(0, h)
        return Detections(boxes, pred[:, 4].copy(), pred[:, 5].astype(np.int64))


def _metadata_names(text: str | None) -> list[str] | None:
    """Ultralytics stores names as the text of a dict: ``{0: 'cat', 1: 'dog'}``."""
    if not text:
        return None
    try:
        value = ast.literal_eval(text)
        if isinstance(value, dict):
            try:
                keys = sorted(value, key=int)
            except (ValueError, TypeError):
                keys = sorted(value)
            value = [value[k] for k in keys]
        elif isinstance(value, str):
            return [value] if value else None
        return [str(v) for v in value] or None
    except (ValueError, SyntaxError, TypeError):
        return None


def _yolov5_rows(size: int) -> int:
    """Rows in a YOLOv5 head: 3 anchors on every grid cell at strides 8, 16 and 32."""
    return 3 * sum((-(-size // stride)) ** 2 for stride in (8, 16, 32))


def _layout(
    shape: tuple[int, ...], classes: int | None, size: int
) -> tuple[type[YoloNMS], int | None]:
    """Pick the postprocessor from the output shape. Returns it with the class count."""
    if len(shape) == 3:
        _, a, b = shape
        # a one-class YOLOv5 head is also (B, N, 6); its row count is set by the input size
        if b == 6 and a == _yolov5_rows(size) and classes in (None, 1):
            return YoloNMS, 1
        # end-to-end files have a few hundred rows; a larger (B, N, 6) is a YOLOv5 head
        if b == 6 and a <= 1000:
            return _EndToEnd, classes
        if classes is None:
            classes = a - 4 if a < b else b - 5
        if classes > 0 and a == 4 + classes:
            return _AnchorlessNMS, classes
        if classes > 0 and b == 5 + classes:
            return YoloNMS, classes
    raise ValueError(
        f"Unrecognised output shape {shape}"
        + (f" for {classes} classes" if classes else "")
        + ". Only YOLO-style detection models are supported; wrap other models in odii.Pipeline."
    )


def load_yolo_onnx(
    path: str | Path,
    *,
    device: str = "auto",
    class_names=None,
    providers=None,
    size: int | None = None,
    _session=None,
) -> Pipeline:
    """Build a Pipeline for a YOLO-style ``.onnx`` file. ``odii.load("model.onnx")`` calls this."""
    path = Path(path)
    if providers is None and device == "cpu":
        providers = ["CPUExecutionProvider"]
    stage = _Stage(path, providers=providers, session=_session)
    session = stage.session
    inputs, outputs = session.get_inputs(), session.get_outputs()
    meta = dict(session.get_modelmeta().custom_metadata_map)

    task = meta.get("task", "detect")
    if task != "detect" or len(inputs) != 1 or len(outputs) != 1:
        raise ValueError(
            f"{path.name} is not a plain detection model (task {task!r}, {len(inputs)} inputs, "
            f"{len(outputs)} outputs)."
        )
    batch, channels, height, width = inputs[0].shape
    if channels != 3:
        raise ValueError(f"{path.name} takes {channels} channels; only 3 are supported.")
    if isinstance(height, int) and isinstance(width, int):
        if height != width:
            raise ValueError(f"{path.name} has a {height}x{width} input; only square inputs work.")
        if size is not None and size != height:
            raise ValueError(f"{path.name} only accepts size={height}.")
        size, fixed_size = height, True
    else:
        saved = _metadata_names(meta.get("imgsz"))
        size, fixed_size = size or (int(saved[0]) if saved else 640), False
        size = fit_to_stride(size, 32)  # before the trial run below
    stage.fixed_batch = batch == 1

    names = class_names
    names = _resolve_names(names) if names is not None else _metadata_names(meta.get("names"))

    # output sizes are often symbolic, so run the model once to see the real shape
    shape = stage(np.zeros((1, 3, size, size), dtype=np.float32)).shape
    post_type, classes = _layout(shape, len(names) if names else None, size)
    if names is None:
        if classes is None:
            raise ValueError(f"{path.name} does not name its classes; pass class_names=.")
        names = [str(i) for i in range(classes)]

    licence = meta.get("license")
    if licence and "GPL" in licence.upper():
        warnings.warn(
            f"{path.name} says its licence is {licence}. ODII's licence does not cover model "
            "files; check that you may use this one.",
            UserWarning,
            stacklevel=3,
        )

    # a fixed-size file gets exactly the size it declares
    pre = Letterbox(size, stride=1 if fixed_size else 32)
    pre.fixed_size = fixed_size
    pipeline = Pipeline(pre, stage, post_type(), class_names=names, device="cpu")
    pipeline.weights_license = licence
    return pipeline
