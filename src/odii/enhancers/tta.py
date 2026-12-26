"""Native tensor/array-level Test-Time Augmentation enhancer (torch-free)."""

from __future__ import annotations

import inspect
import math
import sys
from collections.abc import Sequence

import numpy as np

from odii._kernels import wbf
from odii.detections import Detections
from odii.enhancers._chain import (
    check_merge_iou,
    finish_frame,
    lift_spatial,
    prepare_frame,
    rejected_result,
    scale_detector,
)
from odii.pipeline import Pipeline, _load_for
from odii.post import (
    ClassFilter,
    apply_per_class_conf,
    merge_boxes,
    resolve_per_class_conf,
)

_VALID_FLIPS = ("h", "v")
_VALID_MERGERS = ("wbf", "nms", "soft_nms", "diou_nms")


def _validate_flips(flips: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for f in flips:
        if f not in _VALID_FLIPS:
            raise ValueError(
                f"Invalid flips entry {f!r}. Expected values from {_VALID_FLIPS}."
            )
        if f not in seen:
            seen.add(f)
            out.append(f)
    return tuple(out)


def _validate_scales(scales: Sequence[float]) -> tuple[float, ...]:
    out: list[float] = []
    for s in scales:
        if isinstance(s, bool) or not isinstance(
            s, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"scales entries must be positive real numbers, got {s!r}")
        sf = float(s)
        if not math.isfinite(sf) or sf <= 0.0:
            raise ValueError(f"scales entries must be finite and > 0, got {s!r}")
        out.append(sf)
    if not out:
        raise ValueError("scales must be non-empty.")
    return tuple(out)


def _validate_inner_conf(inner_conf: float | None) -> float | None:
    if inner_conf is None:
        return None
    if isinstance(inner_conf, bool) or not isinstance(
        inner_conf, (int, float, np.integer, np.floating)
    ):
        raise TypeError(
            f"inner_conf must be a real number, got {type(inner_conf).__name__}"
        )
    val = float(inner_conf)
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"inner_conf must be in [0.0, 1.0], got {inner_conf!r}")
    return val


def _is_nchw_tensor_or_array(x) -> bool:
    if isinstance(x, np.ndarray):
        return x.ndim == 4
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(x, torch.Tensor):
        return x.ndim == 4
    return False


def _flip_nchw(x, flip: str):
    if isinstance(x, np.ndarray):
        if flip == "h":
            return np.ascontiguousarray(x[..., ::-1])
        return np.ascontiguousarray(x[..., ::-1, :])
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(x, torch.Tensor):
        dim = -1 if flip == "h" else -2
        return torch.flip(x, dims=[dim])
    raise TypeError(f"Unsupported tensor type for TTA flip: {type(x).__name__}")


def _concat_batch(xs):
    first = xs[0]
    if isinstance(first, np.ndarray):
        return np.concatenate(xs, axis=0)
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(first, torch.Tensor):
        return torch.cat(xs, dim=0)
    raise TypeError(f"Unsupported tensor type for TTA batch concat: {type(first).__name__}")


def _is_symmetric_pad(meta, flip: str) -> bool:
    h_s, w_s = meta.orig_size
    h_in, w_in = meta.input_size
    rx, ry = meta.ratio
    pad_x, pad_y = meta.pad
    if flip == "h":
        return abs(w_in - (w_s * rx + 2.0 * pad_x)) <= 1.0
    return abs(h_in - (h_s * ry + 2.0 * pad_y)) <= 1.0


def _invert_flip(
    det: Detections,
    flip: str,
    orig_size: tuple[int, int],
    *,
    meta=None,
    tensor_flipped: bool = False,
) -> Detections:
    if len(det) == 0:
        return det
    xyxy = det.xyxy.astype(np.float32, copy=True)
    h_s, w_s = orig_size
    if tensor_flipped and meta is not None:
        h_in, w_in = meta.input_size
        rx, ry = meta.ratio
        pad_x, pad_y = meta.pad
        if flip == "h":
            span = (w_in - 2.0 * pad_x) / rx
            x1 = np.clip(span - xyxy[:, 2], 0.0, float(w_s))
            x2 = np.clip(span - xyxy[:, 0], 0.0, float(w_s))
            xyxy[:, 0], xyxy[:, 2] = x1, x2
        else:
            span = (h_in - 2.0 * pad_y) / ry
            y1 = np.clip(span - xyxy[:, 3], 0.0, float(h_s))
            y2 = np.clip(span - xyxy[:, 1], 0.0, float(h_s))
            xyxy[:, 1], xyxy[:, 3] = y1, y2
    elif flip == "h":
        x1 = np.clip(float(w_s) - xyxy[:, 2], 0.0, float(w_s))
        x2 = np.clip(float(w_s) - xyxy[:, 0], 0.0, float(w_s))
        xyxy[:, 0], xyxy[:, 2] = x1, x2
    else:
        y1 = np.clip(float(h_s) - xyxy[:, 3], 0.0, float(h_s))
        y2 = np.clip(float(h_s) - xyxy[:, 1], 0.0, float(h_s))
        xyxy[:, 1], xyxy[:, 3] = y1, y2
    return Detections(xyxy, det.scores, det.class_ids, det.class_names, meta=dict(det.meta))


def _scale_and_clip(
    det: Detections, sx: float, sy: float, width: int, height: int
) -> Detections:
    if len(det) == 0:
        return det
    xyxy = det.xyxy.astype(np.float32, copy=True)
    if sx != 1.0:
        xyxy[:, [0, 2]] /= float(sx)
    if sy != 1.0:
        xyxy[:, [1, 3]] /= float(sy)
    xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0.0, float(width))
    xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0.0, float(height))
    return Detections(xyxy, det.scores, det.class_ids, det.class_names, meta=dict(det.meta))


def _supports_inner_conf(detector) -> bool:
    try:
        sig = inspect.signature(detector.__call__)
    except (TypeError, ValueError):
        return False
    return "_inner_conf" in sig.parameters


def _merge_quality_meta(passes: list[Detections]):
    first = None
    for d in passes:
        if not d.meta or "quality" not in d.meta:
            continue
        q = d.meta["quality"]
        if isinstance(q, dict) and q.get("passed") is False:
            return q
        if first is None:
            first = q
    return first


class TTAPipeline:
    """Wrap a detector or ``Pipeline`` to run Test-Time Augmentation with disagreement.

    For plain ``Pipeline`` instances (without ``pre_hooks``, ``quality_gate``, or
    ``post_filters``), preprocesses once per scale, flips the preprocessed NCHW
    array/tensor directly when padding is symmetric, and runs all views for each
    scale in a single batched forward pass. For nested enhancers or non-``Pipeline``
    detectors, falls back to image-level flips and resizes while propagating
    ``_inner_conf`` when supported.

    ``merge_iou`` is the overlap at which boxes from different views are merged. By
    default it is the call's ``iou``, which the detector also uses for its own NMS.
    """

    def __init__(
        self,
        detector,
        flips: Sequence[str] = ("h",),
        scales: Sequence[float] = (1.0,),
        merge: str = "wbf",
        inner_conf: float | None = None,
        merge_iou: float | None = None,
    ) -> None:
        self.flips = _validate_flips(flips)
        self.scales = _validate_scales(scales)
        if merge not in _VALID_MERGERS:
            raise ValueError(
                f"Invalid merge method {merge!r}. Expected one of {_VALID_MERGERS}."
            )
        self.inner_conf = _validate_inner_conf(inner_conf)
        self.merge_iou = check_merge_iou(merge_iou)
        self.detector = detector
        self.merge = merge
        self._inner_supports_inner_conf = _supports_inner_conf(detector)
        for scale in self.scales:
            scale_detector(detector, scale)  # fail now if the input size can't change

    @property
    def class_names(self) -> list[str]:
        return list(getattr(self.detector, "class_names", []))

    def warmup(self, n: int = 2, shape: tuple[int, int] | None = None) -> TTAPipeline:
        if hasattr(self.detector, "warmup"):
            self.detector.warmup(n=n, shape=shape)
        return self

    def stream(self, source, **kwargs):
        """Stream frames from ``source`` through this TTA pipeline."""
        from odii.io.stream import stream as _stream

        return _stream(self, source, **kwargs)

    def track(self, source, **kwargs):
        """Stream ``source`` through this TTA pipeline and give each object an id."""
        from odii.tracking.run import track as _track

        return _track(self, source, **kwargs)

    def _can_use_fast_path(self) -> bool:
        det = self.detector
        if not isinstance(det, Pipeline):
            return False
        return not (det.pre_hooks.hooks or det.quality_gate is not None or det.post_filters)

    def _resolve_params(
        self,
        conf: float | dict | None,
        iou: float | None,
        inner_conf_override: float | None,
    ) -> tuple[float | dict, float, float, float]:
        default_conf = getattr(self.detector, "conf", 0.5)
        eff_conf = default_conf if conf is None else conf
        default_scalar_conf = (
            float(default_conf)
            if isinstance(default_conf, (int, float, np.integer, np.floating))
            and not isinstance(default_conf, bool)
            else 0.5
        )
        eff_iou = float(getattr(self.detector, "iou", 0.45) if iou is None else iou)

        if inner_conf_override is not None:
            eff_inner_conf = float(inner_conf_override)
        elif self.inner_conf is not None:
            eff_inner_conf = self.inner_conf
        else:
            if isinstance(eff_conf, dict):
                conf_min, _, _ = resolve_per_class_conf(
                    eff_conf, self.class_names, default=default_scalar_conf
                )
            else:
                conf_min = float(eff_conf)
            eff_inner_conf = min(conf_min, 0.1)

        return eff_conf, default_scalar_conf, eff_iou, eff_inner_conf

    def _fuse(
        self,
        passes: list[Detections],
        names: list[str],
        iou_threshold: float,
    ) -> Detections:
        if self.merge == "wbf":
            boxes_list = [d.xyxy for d in passes]
            scores_list = [d.scores for d in passes]
            labels_list = [d.class_ids for d in passes]
            # Use conf_type="avg" for TTA since every view sees the full image.
            boxes, scores, labels, disagreement = wbf(
                boxes_list,
                scores_list,
                labels_list,
                iou_threshold=iou_threshold,
                skip_box_thr=0.0,
                conf_type="avg",
            )
            return Detections(boxes, scores, labels, names, disagreement=disagreement)

        non_empty = [d for d in passes if len(d) > 0]
        if not non_empty:
            return Detections.empty(names)
        boxes = np.concatenate([d.xyxy for d in non_empty], axis=0)
        scores = np.concatenate([d.scores for d in non_empty], axis=0)
        class_ids = np.concatenate([d.class_ids for d in non_empty], axis=0)
        idx, final_scores = merge_boxes(
            boxes, scores, class_ids, iou_threshold=iou_threshold, method=self.merge
        )
        return Detections(boxes[idx], final_scores, class_ids[idx], names)

    def _resize_for_scale(
        self, img: np.ndarray, scale: float
    ) -> tuple[np.ndarray, float, float]:
        h, w = img.shape[:2]
        if scale == 1.0:
            return img, 1.0, 1.0
        import cv2

        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))
        scaled = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        return scaled, new_w / float(w), new_h / float(h)

    def _run_fast_passes(
        self,
        img: np.ndarray,
        eff_inner_conf: float,
        eff_iou: float,
    ) -> list[Detections] | None:
        h, w = img.shape[:2]
        passes: list[Detections] = []

        for scale in self.scales:
            det: Pipeline = scale_detector(self.detector, scale)
            x0, meta0 = det._pre(img, det.device)
            if not _is_nchw_tensor_or_array(x0):
                return None

            xs = [x0]
            metas = [meta0]
            view_flips: list[str | None] = [None]
            tensor_flipped: list[bool] = [False]

            for flip in self.flips:
                if _is_symmetric_pad(meta0, flip):
                    xs.append(_flip_nchw(x0, flip))
                    metas.append(meta0)
                    view_flips.append(flip)
                    tensor_flipped.append(True)
                else:
                    # Asymmetric padding (e.g. YOLOX top-left align): flipping the padded
                    # canvas would shift content into the pad region where post_batch clips
                    # to orig_size. Flip the image pre-pad and keep a single batched call.
                    import cv2

                    flip_code = 1 if flip == "h" else 0
                    flipped_img = cv2.flip(img, flip_code)
                    xf, metaf = det._pre(flipped_img, det.device)
                    xs.append(xf)
                    metas.append(metaf)
                    view_flips.append(flip)
                    tensor_flipped.append(False)

            batch = xs[0] if len(xs) == 1 else _concat_batch(xs)
            raw = det._model(batch)
            raw_dets = det._post.post_batch(raw, metas, eff_inner_conf, eff_iou)

            for d, flip, m, tf in zip(raw_dets, view_flips, metas, tensor_flipped):
                if flip is not None:
                    d = _invert_flip(d, flip, (h, w), meta=m, tensor_flipped=tf)
                passes.append(_scale_and_clip(d, 1.0, 1.0, w, h))

        return passes

    def _run_fallback_passes(
        self,
        detector,
        img: np.ndarray,
        eff_inner_conf: float,
        eff_iou: float,
    ) -> list[Detections]:
        import cv2

        h, w = img.shape[:2]
        passes: list[Detections] = []
        extra_kwargs = (
            {"_inner_conf": eff_inner_conf} if self._inner_supports_inner_conf else {}
        )

        for scale in self.scales:
            det = scale_detector(detector, scale)
            if det is None:  # no Pipeline inside: resize the image instead
                det = detector
                scaled_img, sx, sy = self._resize_for_scale(img, scale)
            else:
                scaled_img, sx, sy = img, 1.0, 1.0
            sh, sw = scaled_img.shape[:2]

            d0 = det(
                scaled_img, conf=eff_inner_conf, iou=eff_iou, **extra_kwargs
            )
            passes.append(_scale_and_clip(d0, sx, sy, w, h))

            for flip in self.flips:
                flip_code = 1 if flip == "h" else 0
                flipped_img = cv2.flip(scaled_img, flip_code)
                df = det(
                    flipped_img, conf=eff_inner_conf, iou=eff_iou, **extra_kwargs
                )
                df = _invert_flip(df, flip, (sh, sw))
                passes.append(_scale_and_clip(df, sx, sy, w, h))

        return passes

    def _run_single(
        self,
        image,
        eff_conf: float | dict,
        default_scalar_conf: float,
        eff_iou: float,
        eff_inner_conf: float,
    ) -> Detections:
        detector, frame = lift_spatial(self.detector)
        offset, quality = (0.0, 0.0), None
        if frame is None:
            img = _load_for(self.detector, image)
        else:
            img, offset, quality, rejected = prepare_frame(frame, image)
            if rejected:
                return rejected_result(self.class_names, quality)

        used_fast = False
        passes: list[Detections] | None = None
        if self._can_use_fast_path():
            passes = self._run_fast_passes(img, eff_inner_conf, eff_iou)
            used_fast = passes is not None
        if passes is None:
            passes = self._run_fallback_passes(detector, img, eff_inner_conf, eff_iou)

        names = self.class_names
        if not names:
            for d in passes:
                if d.class_names:
                    names = list(d.class_names)
                    break

        merge_iou = eff_iou if self.merge_iou is None else self.merge_iou
        fused = self._fuse(passes, names, iou_threshold=merge_iou)
        if quality is None:
            quality = _merge_quality_meta(passes)
        if quality is not None:
            fused.meta["quality"] = quality
        if (
            used_fast
            and isinstance(self.detector, Pipeline)
            and (self.detector.classes is not None or self.detector.exclude_classes is not None)
        ):
            fused = ClassFilter(
                self.detector.classes, self.detector.exclude_classes
            )(fused)
        fused = apply_per_class_conf(fused, eff_conf, default=default_scalar_conf)
        if frame is not None:
            fused = finish_frame(frame, fused, offset, quality)
        return fused

    def __call__(
        self,
        image,
        conf: float | dict | None = None,
        iou: float | None = None,
        batch_size: int | None = None,
        _inner_conf: float | None = None,
    ):
        del batch_size  # accepted for compatibility with nested enhancers (e.g. TiledPipeline)
        eff_conf, default_scalar_conf, eff_iou, eff_inner_conf = self._resolve_params(
            conf, iou, _inner_conf
        )
        if isinstance(image, (list, tuple)):
            if not image:
                return []
            return [
                self._run_single(
                    im,
                    eff_conf,
                    default_scalar_conf,
                    eff_iou,
                    eff_inner_conf,
                )
                for im in image
            ]
        return self._run_single(
            image,
            eff_conf,
            default_scalar_conf,
            eff_iou,
            eff_inner_conf,
        )


def tta(detector, **kwargs) -> TTAPipeline:
    """Wrap a detector or ``Pipeline`` in a :class:`TTAPipeline`."""
    return TTAPipeline(detector, **kwargs)


__all__ = ["TTAPipeline", "tta"]
