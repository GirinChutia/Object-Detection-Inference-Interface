from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .detections import Detections
from .stages import ModelStage, Postprocessor, Preprocessor, check_compatible


def read_image(image, preserve_depth: bool = False) -> np.ndarray:
    """Normalise path / ndarray (BGR) / PIL image to a ndarray.

    When ``preserve_depth=False`` (default), matches Phase A behavior and returns
    a 3-channel uint8 BGR array. When ``preserve_depth=True``, file paths are read
    with ``cv2.IMREAD_UNCHANGED`` and ndarray inputs are passed through unchanged.
    """
    if isinstance(image, (str, Path)):
        import cv2

        p = Path(image)
        if not p.is_file():
            raise FileNotFoundError(f"Image not found: {p}")
        flags = cv2.IMREAD_UNCHANGED if preserve_depth else cv2.IMREAD_COLOR
        arr = cv2.imread(str(p), flags)
        if arr is None:
            raise ValueError(f"Could not decode image: {p}")
        return arr
    if isinstance(image, np.ndarray):
        if preserve_depth:
            return image
        if image.ndim == 2:
            return np.stack([image] * 3, axis=-1)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected an HxWx3 array, got shape {image.shape}")
        return image
    if hasattr(image, "convert") and hasattr(image, "size"):  # PIL.Image
        if preserve_depth:
            arr = np.asarray(image)
            if arr.ndim == 3 and arr.shape[2] == 3:
                return np.ascontiguousarray(arr[:, :, ::-1])
            return np.ascontiguousarray(arr)
        return np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
    raise TypeError(f"Unsupported image type: {type(image).__name__}")


def _concat_batch(xs):
    first = xs[0]
    if isinstance(first, np.ndarray):
        return np.concatenate(xs, axis=0)
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(first, torch.Tensor):
        return torch.cat(xs, dim=0)
    return xs


def _shape_key(x, idx: int) -> tuple:
    if isinstance(x, np.ndarray):
        return ("np", x.shape[1:])
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(x, torch.Tensor):
        return ("torch", tuple(x.shape[1:]))
    return ("other", idx)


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
        conf: float = 0.5,
        iou: float = 0.45,
        dtype: str = "fp32",
    ):
        self.conf = conf
        self.iou = iou
        self.dtype = dtype
        if not isinstance(model, ModelStage):
            model = ModelStage(
                model,
                input_format=model_input_format,
                output_format=model_output_format,
                dtype=dtype,
            )
        self._pre, self._model, self._post = pre, model, post
        self.class_names = _resolve_names(class_names)
        self._check()
        if self._model.is_torch:
            from .device import resolve_device

            self.device = resolve_device(device)
            self._model.to(self.device)
        else:
            self.device = None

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
            v = ModelStage(v, dtype=self.dtype)
        old, self._model = self._model, v
        self._restore_on_error(old, "_model")
        if self._model.is_torch:
            if self.device is None:
                from .device import resolve_device

                self.device = resolve_device("auto")
            try:
                self._model.to(self.device)
            except Exception:
                self._model = old
                raise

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

    def warmup(self, n: int = 2, shape: tuple[int, int] | None = None) -> Pipeline:
        if shape is None:
            size = getattr(self._pre, "size", 640)
            h, w = (size, size) if isinstance(size, int) else (size[0], size[1])
        else:
            h, w = shape
        dummy = np.zeros((h, w, 3), dtype=np.uint8)
        x, _ = self._pre(dummy, self.device)
        for _ in range(n):
            self._model(x)
        return self

    def __call__(
        self,
        image,
        conf: float | None = None,
        iou: float | None = None,
        batch_size: int = 8,
    ):
        conf = self.conf if conf is None else conf
        iou = self.iou if iou is None else iou
        if isinstance(image, (list, tuple)):
            if batch_size < 1:
                raise ValueError(f"batch_size must be >= 1, got {batch_size}")
            if not image:
                return []
            return self._call_batch(image, conf, iou, batch_size)
        img = read_image(image)
        x, meta = self._pre(img, self.device)
        raw = self._model(x)
        det = self._post(raw, meta, conf, iou)
        det.class_names = self.class_names
        return det

    def _call_batch(self, images, conf: float, iou: float, batch_size: int) -> list[Detections]:
        imgs = [read_image(im) for im in images]
        n = len(imgs)
        results: list[Detections | None] = [None] * n

        # Fast path: single uniform raw shape or fixed-size preprocessor can use pre_batch directly
        same_raw_shape = len({im.shape[:2] for im in imgs}) == 1
        fixed_size = bool(getattr(self._pre, "fixed_size", False))
        if same_raw_shape or fixed_size:
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                batch, metas = self._pre.pre_batch(imgs[start:end], self.device)
                raw = self._model(batch)
                dets = self._post.post_batch(raw, metas, conf, iou)
                for offset, det in enumerate(dets):
                    det.class_names = self.class_names
                    results[start + offset] = det
            return results  # type: ignore[return-value]

        # Variable-shape path: preprocess individually, group by output tensor shape, preserve order
        items = [self._pre(im, self.device) for im in imgs]
        groups: dict[tuple, list[int]] = {}
        for idx, (x, _) in enumerate(items):
            groups.setdefault(_shape_key(x, idx), []).append(idx)

        for indices in groups.values():
            for start in range(0, len(indices), batch_size):
                chunk_idx = indices[start : start + batch_size]
                xs = [items[i][0] for i in chunk_idx]
                metas = [items[i][1] for i in chunk_idx]
                batch = xs[0] if len(xs) == 1 else _concat_batch(xs)
                raw = self._model(batch)
                dets = self._post.post_batch(raw, metas, conf, iou)
                for i, det in zip(chunk_idx, dets):
                    det.class_names = self.class_names
                    results[i] = det
        return results  # type: ignore[return-value]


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
