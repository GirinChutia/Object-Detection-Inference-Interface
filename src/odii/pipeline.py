from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import numpy as np

from .detections import Detections
from .post.filters import ClassFilter, apply_per_class_conf, resolve_per_class_conf
from .pre.hooks import ComposePre, PreHook, ROICrop, Windowing
from .stages import ModelStage, Postprocessor, Preprocessor, check_compatible


def _flatten_pre_hooks(pre_hooks) -> list[PreHook]:
    if not pre_hooks:
        return []
    if isinstance(pre_hooks, ComposePre):
        out: list[PreHook] = []
        for h in pre_hooks.hooks:
            out.extend(_flatten_pre_hooks(h))
        return out
    if isinstance(pre_hooks, PreHook):
        return [pre_hooks]
    out = []
    for h in pre_hooks:
        out.extend(_flatten_pre_hooks(h))
    return out


def _normalize_pre_hooks(pre_hooks) -> ComposePre:
    if isinstance(pre_hooks, ComposePre) and not any(
        isinstance(h, ComposePre) for h in pre_hooks.hooks
    ):
        return pre_hooks
    return ComposePre(_flatten_pre_hooks(pre_hooks))


def _check_requires_windowing(arr: np.ndarray) -> None:
    if arr.dtype in (np.uint16, np.int16) or np.issubdtype(arr.dtype, np.floating):
        raise ValueError(
            f"Image with dtype {arr.dtype} requires Windowing() in pre_hooks "
            "to convert high-bit-depth or float inputs to 8-bit BGR."
        )
    if arr.ndim == 3 and arr.shape[2] == 4:
        raise ValueError(
            f"Image with 4 channels (shape {arr.shape}) requires Windowing() in pre_hooks "
            "to convert 4-channel inputs to 3-channel BGR."
        )


def _load_image(image, has_windowing: bool) -> np.ndarray:
    if has_windowing:
        return read_image(image, preserve_depth=True)
    if isinstance(image, np.ndarray):
        _check_requires_windowing(image)
        return read_image(image, preserve_depth=False)
    if hasattr(image, "convert") and hasattr(image, "size"):  # PIL.Image
        mode = getattr(image, "mode", "")
        if mode.startswith("I") or mode == "F":
            raise ValueError(
                f"PIL image with mode {mode!r} requires Windowing() in pre_hooks "
                "to convert high-bit-depth or float inputs to 8-bit BGR."
            )
        return read_image(image, preserve_depth=False)
    if isinstance(image, (str, Path)):
        import cv2

        p = Path(image)
        if not p.is_file():
            raise FileNotFoundError(f"Image not found: {p}")
        peek = cv2.imread(str(p), cv2.IMREAD_ANYDEPTH)
        if peek is None:
            raise ValueError(f"Could not decode image: {p}")
        if peek.dtype != np.uint8:
            raise ValueError(
                f"Image with dtype {peek.dtype} requires Windowing() in pre_hooks "
                "to convert high-bit-depth or float inputs to 8-bit BGR."
            )
        return read_image(p, preserve_depth=False)
    return read_image(image, preserve_depth=False)


def _detector_has_windowing(detector) -> bool:
    """True if ``detector`` (or what it wraps) converts high-bit-depth input itself."""
    if detector is None:
        return False
    if getattr(detector, "_has_windowing", False):
        return True
    pre_hooks = getattr(detector, "pre_hooks", None)
    if pre_hooks is not None:
        if isinstance(pre_hooks, Windowing):
            return True
        hooks = getattr(pre_hooks, "hooks", pre_hooks)
        if isinstance(hooks, (list, tuple)) and any(isinstance(h, Windowing) for h in hooks):
            return True
    for attr in ("detector", "primary"):
        inner = getattr(detector, attr, None)
        if inner is not None and inner is not detector:
            return _detector_has_windowing(inner)
    inners = getattr(detector, "detectors", None)
    if isinstance(inners, (list, tuple)) and inners:
        return all(_detector_has_windowing(d) for d in inners)
    return False


def _wraps_pipeline(detector) -> bool:
    if isinstance(detector, Pipeline):
        return True
    for attr in ("detector", "primary"):
        inner = getattr(detector, attr, None)
        if inner is not None and inner is not detector:
            return _wraps_pipeline(inner)
    inners = getattr(detector, "detectors", None)
    return isinstance(inners, (list, tuple)) and any(_wraps_pipeline(d) for d in inners)


def _load_for(detector, image) -> np.ndarray:
    """Load ``image`` for ``detector`` the way ``Pipeline.__call__`` would.

    Detectors that don't wrap any ``Pipeline`` keep the plain 8-bit ``read_image``.
    """
    if _detector_has_windowing(detector):
        return _load_image(image, True)
    if _wraps_pipeline(detector):
        return _load_image(image, False)
    return read_image(image)


def _display_image(detector, image: np.ndarray) -> np.ndarray:
    """8-bit BGR version of a loaded image, for drawing: windowed as ``detector`` does."""
    if image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3:
        return image
    pre_hooks = getattr(detector, "pre_hooks", None)
    hooks = getattr(pre_hooks, "hooks", ())
    window = next((h for h in hooks if isinstance(h, Windowing)), None)
    if window is None and image.dtype == np.uint8:
        window = lambda im: read_image(im[:, :, :3] if im.ndim == 3 else im)
    return (window or Windowing())(image)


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
            if arr.ndim == 3 and arr.shape[2] == 4:
                return np.ascontiguousarray(arr[:, :, [2, 1, 0, 3]])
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
        conf: float | dict = 0.5,
        iou: float = 0.45,
        dtype: str = "fp32",
        pre_hooks=(),
        quality_gate=None,
        classes=None,
        exclude_classes=None,
        post_filters=(),
        provenance: bool = False,
        model_name: str | None = None,
        weights_sha256: str | None = None,
    ):
        self.conf = conf
        self.iou = iou
        self.dtype = dtype
        self._pre_hooks = _normalize_pre_hooks(pre_hooks)
        self.quality_gate = quality_gate
        self.classes = list(classes) if classes is not None else None
        self.exclude_classes = list(exclude_classes) if exclude_classes is not None else None
        self.post_filters = tuple(post_filters) if post_filters is not None else ()
        self.provenance = bool(provenance)
        self.model_name = model_name
        self.weights_sha256 = weights_sha256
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

    @property
    def pre_hooks(self) -> ComposePre:
        return self._pre_hooks

    @pre_hooks.setter
    def pre_hooks(self, v):
        self._pre_hooks = _normalize_pre_hooks(v)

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

    def stream(self, source, **kwargs):
        """Stream frames from ``source`` through this pipeline."""
        from .io.stream import stream as _stream

        return _stream(self, source, **kwargs)

    def track(self, source, **kwargs):
        """Stream ``source`` through this pipeline and give each object an id."""
        from .tracking.run import track as _track

        return _track(self, source, **kwargs)

    def _default_scalar_conf(self) -> float:
        if isinstance(self.conf, (int, float, np.integer, np.floating)) and not isinstance(self.conf, bool):
            return float(self.conf)
        return 0.5

    def _split_hooks(self) -> tuple[bool, list[ROICrop], list[PreHook]]:
        hooks = self._pre_hooks.hooks
        has_windowing = any(isinstance(h, Windowing) for h in hooks)
        roi_hooks = [h for h in hooks if isinstance(h, ROICrop)]
        other_hooks = [h for h in hooks if not isinstance(h, ROICrop)]
        return has_windowing, roi_hooks, other_hooks

    def _prepare_image(
        self,
        image,
        has_windowing: bool,
        roi_hooks: list[ROICrop],
    ) -> tuple[np.ndarray, tuple[float, float], dict | None, bool]:
        img = _load_image(image, has_windowing)
        ox, oy = 0.0, 0.0
        for hook in roi_hooks:
            img, (dx, dy) = hook.crop_with_offset(img)
            ox += dx
            oy += dy
        quality_meta = None
        if self.quality_gate is not None:
            qr = self.quality_gate(img)
            quality_meta = qr.to_dict()
            if not qr.passed and self.quality_gate.action == "reject":
                return img, (ox, oy), quality_meta, True
        return img, (ox, oy), quality_meta, False

    def _build_provenance(self, eff_conf, eff_iou: float, meta, elapsed_ms: float) -> dict:
        runtime = "torch" if self._model.is_torch else getattr(self._model, "runtime_name", "custom")
        input_size = (
            list(meta.input_size)
            if meta is not None and getattr(meta, "input_size", None) is not None
            else None
        )
        return {
            "model": self.model_name,
            "runtime": runtime,
            "weights_sha256": self.weights_sha256,
            "conf": dict(eff_conf) if isinstance(eff_conf, dict) else eff_conf,
            "iou": eff_iou,
            "input_size": input_size,
            "pre_hooks": [h.to_config() for h in self._pre_hooks.hooks if hasattr(h, "to_config")],
            "latency_ms": elapsed_ms,
        }

    def _finalize_detection(
        self,
        det: Detections,
        meta,
        roi_offset: tuple[float, float],
        quality_meta: dict | None,
        eff_conf,
        is_per_class_conf: bool,
        default_scalar_conf: float,
        eff_classes,
        eff_exclude,
        eff_iou: float = 0.0,
        elapsed_ms: float | None = None,
    ) -> Detections:
        det.class_names = self.class_names
        ox = roi_offset[0] + meta.roi_offset[0]
        oy = roi_offset[1] + meta.roi_offset[1]
        if (ox != 0.0 or oy != 0.0) and len(det) > 0:
            det.xyxy[:, [0, 2]] += ox
            det.xyxy[:, [1, 3]] += oy
        if quality_meta is not None:
            det.meta["quality"] = quality_meta
        if self.provenance and elapsed_ms is not None:
            det.meta["provenance"] = self._build_provenance(eff_conf, eff_iou, meta, elapsed_ms)
        if is_per_class_conf:
            det = apply_per_class_conf(det, eff_conf, default=default_scalar_conf)
        if eff_classes is not None or eff_exclude is not None:
            det = ClassFilter(eff_classes, eff_exclude)(det)
        for post_filter in self.post_filters:
            det = post_filter(det)
        return det

    def __call__(
        self,
        image,
        conf: float | dict | None = None,
        iou: float | None = None,
        classes=None,
        exclude_classes=None,
        batch_size: int = 8,
    ):
        eff_conf = self.conf if conf is None else conf
        iou = self.iou if iou is None else iou
        eff_classes = self.classes if classes is None else classes
        eff_exclude = self.exclude_classes if exclude_classes is None else exclude_classes
        default_scalar_conf = self._default_scalar_conf()
        is_per_class_conf = isinstance(eff_conf, dict)
        post_conf, _, _ = resolve_per_class_conf(
            eff_conf, self.class_names, default=default_scalar_conf
        )
        has_windowing, roi_hooks, other_hooks = self._split_hooks()

        if isinstance(image, (list, tuple)):
            if batch_size < 1:
                raise ValueError(f"batch_size must be >= 1, got {batch_size}")
            if not image:
                return []
            return self._call_batch(
                image,
                post_conf,
                eff_conf,
                is_per_class_conf,
                default_scalar_conf,
                iou,
                eff_classes,
                eff_exclude,
                batch_size,
                has_windowing,
                roi_hooks,
                other_hooks,
            )

        t0 = time.perf_counter() if self.provenance else 0.0
        img, roi_offset, quality_meta, rejected = self._prepare_image(
            image, has_windowing, roi_hooks
        )
        if rejected:
            det = Detections.empty(self.class_names)
            det.meta["quality"] = quality_meta
            if self.provenance:
                det.meta["provenance"] = self._build_provenance(
                    eff_conf, iou, None, (time.perf_counter() - t0) * 1000.0
                )
            return det
        for hook in other_hooks:
            img = hook(img)
        x, meta = self._pre(img, self.device)
        raw = self._model(x)
        det = self._post(raw, meta, post_conf, iou)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 if self.provenance else None
        return self._finalize_detection(
            det,
            meta,
            roi_offset,
            quality_meta,
            eff_conf,
            is_per_class_conf,
            default_scalar_conf,
            eff_classes,
            eff_exclude,
            eff_iou=iou,
            elapsed_ms=elapsed_ms,
        )

    def _call_batch(
        self,
        images,
        post_conf: float,
        eff_conf,
        is_per_class_conf: bool,
        default_scalar_conf: float,
        iou: float,
        eff_classes,
        eff_exclude,
        batch_size: int,
        has_windowing: bool,
        roi_hooks: list[ROICrop],
        other_hooks: list[PreHook],
    ) -> list[Detections]:
        n = len(images)
        results: list[Detections | None] = [None] * n
        active_indices: list[int] = []
        active_imgs: list[np.ndarray] = []
        active_offsets: list[tuple[float, float]] = []
        active_quality: list[dict | None] = []

        for idx, im in enumerate(images):
            t_q = time.perf_counter() if self.provenance else 0.0
            img, roi_offset, quality_meta, rejected = self._prepare_image(
                im, has_windowing, roi_hooks
            )
            if rejected:
                det = Detections.empty(self.class_names)
                det.meta["quality"] = quality_meta
                if self.provenance:
                    det.meta["provenance"] = self._build_provenance(
                        eff_conf, iou, None, (time.perf_counter() - t_q) * 1000.0
                    )
                results[idx] = det
                continue
            for hook in other_hooks:
                img = hook(img)
            active_indices.append(idx)
            active_imgs.append(img)
            active_offsets.append(roi_offset)
            active_quality.append(quality_meta)

        if not active_indices:
            return results  # type: ignore[return-value]

        # Fast path: single uniform raw shape or fixed-size preprocessor can use pre_batch directly
        same_raw_shape = len({im.shape[:2] for im in active_imgs}) == 1
        fixed_size = bool(getattr(self._pre, "fixed_size", False))
        if same_raw_shape or fixed_size:
            for start in range(0, len(active_indices), batch_size):
                end = min(start + batch_size, len(active_indices))
                t_chunk = time.perf_counter() if self.provenance else 0.0
                batch, metas = self._pre.pre_batch(active_imgs[start:end], self.device)
                raw = self._model(batch)
                dets = self._post.post_batch(raw, metas, post_conf, iou)
                elapsed_ms = (time.perf_counter() - t_chunk) * 1000.0 if self.provenance else None
                for offset, det in enumerate(dets):
                    pos = start + offset
                    results[active_indices[pos]] = self._finalize_detection(
                        det,
                        metas[offset],
                        active_offsets[pos],
                        active_quality[pos],
                        eff_conf,
                        is_per_class_conf,
                        default_scalar_conf,
                        eff_classes,
                        eff_exclude,
                        eff_iou=iou,
                        elapsed_ms=elapsed_ms,
                    )
            return results  # type: ignore[return-value]

        # Variable-shape path: preprocess individually, group by output tensor shape, preserve order
        items = [self._pre(im, self.device) for im in active_imgs]
        groups: dict[tuple, list[int]] = {}
        for pos, (x, _) in enumerate(items):
            groups.setdefault(_shape_key(x, pos), []).append(pos)

        for positions in groups.values():
            for start in range(0, len(positions), batch_size):
                t_chunk = time.perf_counter() if self.provenance else 0.0
                chunk_pos = positions[start : start + batch_size]
                xs = [items[pos][0] for pos in chunk_pos]
                metas = [items[pos][1] for pos in chunk_pos]
                batch = xs[0] if len(xs) == 1 else _concat_batch(xs)
                raw = self._model(batch)
                dets = self._post.post_batch(raw, metas, post_conf, iou)
                elapsed_ms = (time.perf_counter() - t_chunk) * 1000.0 if self.provenance else None
                for pos, meta, det in zip(chunk_pos, metas, dets):
                    results[active_indices[pos]] = self._finalize_detection(
                        det,
                        meta,
                        active_offsets[pos],
                        active_quality[pos],
                        eff_conf,
                        is_per_class_conf,
                        default_scalar_conf,
                        eff_classes,
                        eff_exclude,
                        eff_iou=iou,
                        elapsed_ms=elapsed_ms,
                    )
        return results  # type: ignore[return-value]


_NAMES_EXTS = (".txt", ".names", ".yaml", ".yml")


def _resolve_names(names) -> list[str]:
    if names is None:
        return load_coco_names()
    if isinstance(names, (str, Path)):
        p = Path(names)
        if not p.is_file():
            raise FileNotFoundError(f"Class names file not found: {p}")
        if p.suffix.lower() in (".yaml", ".yml"):
            return _yaml_names(p)
        return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return list(names)


def _yaml_names(path: Path) -> list[str]:
    """The ``names`` of a YOLO data.yaml, which are a list or a dict keyed by class number."""
    import yaml

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        names = data["names"]
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names, key=int)]
    except (yaml.YAMLError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path} has no `names` list") from exc
    if not isinstance(names, list) or not names:
        raise ValueError(f"{path} has no `names` list")
    return [str(n) for n in names]


def parse_names(text):
    """Class names typed by a person: the path of a file, or the names separated by commas.

    Returns a path unchanged, so that a missing file is reported when the model loads.
    """
    if text is None or not isinstance(text, str):
        return text
    path = Path(text.strip())
    try:
        is_file = path.is_file()
    except OSError:  # a long list of names is not a valid file name
        is_file = False
    if is_file or path.suffix.lower() in _NAMES_EXTS or "/" in text or "\\" in text:
        return str(path)
    return [n.strip() for n in re.split(r"[,\n]", text) if n.strip()] or None


def load_coco_names() -> list[str]:
    from importlib.resources import files

    txt = files("odii").joinpath("data/coco.names").read_text()
    return [ln.strip() for ln in txt.splitlines() if ln.strip()]


__all__ = ["Detections", "Pipeline", "load_coco_names", "read_image"]
