from __future__ import annotations

from pathlib import Path

import numpy as np

from .detections import Detections
from .stages import ModelStage, Postprocessor, Preprocessor, check_compatible


def read_image(image) -> np.ndarray:
    """Normalise path / ndarray (BGR) / PIL image to a BGR uint8 ndarray."""
    if isinstance(image, (str, Path)):
        import cv2

        p = Path(image)
        if not p.is_file():
            raise FileNotFoundError(f"Image not found: {p}")
        arr = cv2.imread(str(p))
        if arr is None:
            raise ValueError(f"Could not decode image: {p}")
        return arr
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return np.stack([image] * 3, axis=-1)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected an HxWx3 array, got shape {image.shape}")
        return image
    if hasattr(image, "convert") and hasattr(image, "size"):  # PIL.Image
        return np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
    raise TypeError(f"Unsupported image type: {type(image).__name__}")


class Pipeline:
    def __init__(
        self,
        pre: Preprocessor,
        model,
        post: Postprocessor,
        class_names: list[str] | str | Path | None = None,
        device="auto",
        model_input_format: str | None = None,
        model_output_format: str | None = None,
    ):
        from .device import resolve_device

        if not isinstance(model, ModelStage):
            model = ModelStage(
                model, input_format=model_input_format, output_format=model_output_format
            )
        self._pre, self._model, self._post = pre, model, post
        self.class_names = _resolve_names(class_names)
        self._check()
        self.device = resolve_device(device)
        self._model.to(self.device)

    # stages are swappable; every swap re-checks compatibility
    pre = property(lambda s: s._pre)
    model = property(lambda s: s._model)
    post = property(lambda s: s._post)

    @pre.setter
    def pre(self, v):
        old, self._pre = self._pre, v
        self._restore_on_error(old, "_pre")

    @model.setter
    def model(self, v):
        if not isinstance(v, ModelStage):
            v = ModelStage(v)
        old, self._model = self._model, v
        self._restore_on_error(old, "_model")
        self._model.to(self.device)

    @post.setter
    def post(self, v):
        old, self._post = self._post, v
        self._restore_on_error(old, "_post")

    def _restore_on_error(self, old, attr):
        try:
            self._check()
        except ValueError:
            setattr(self, attr, old)
            raise

    def _check(self):
        n = lambda o: type(o).__name__
        check_compatible(self._pre.output_format, self._model.input_format, n(self._pre), n(self._model))
        check_compatible(self._model.output_format, self._post.input_format, n(self._model), n(self._post))

    def __call__(self, image, conf: float = 0.5, iou: float = 0.45):
        if isinstance(image, (list, tuple)):
            return [self(im, conf, iou) for im in image]
        img = read_image(image)
        x, meta = self._pre(img, self.device)
        raw = self._model(x)
        det = self._post(raw, meta, conf, iou)
        det.class_names = self.class_names
        return det


def _resolve_names(names) -> list[str]:
    if names is None:
        return load_coco_names()
    if isinstance(names, (str, Path)):
        p = Path(names)
        if not p.is_file():
            raise FileNotFoundError(f"Class names file not found: {p}")
        return [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]
    return list(names)


def load_coco_names() -> list[str]:
    from importlib.resources import files

    txt = files("odii").joinpath("data/coco.names").read_text()
    return [ln.strip() for ln in txt.splitlines() if ln.strip()]


__all__ = ["Detections", "Pipeline", "load_coco_names", "read_image"]
