"""Native batched tiled / sliced inference enhancer (torch-free)."""

from __future__ import annotations

import inspect

import numpy as np

from odii._kernels import wbf
from odii.detections import Detections
from odii.enhancers._chain import (
    check_merge_iou,
    finish_frame,
    lift_spatial,
    prepare_frame,
    rejected_result,
)
from odii.pipeline import _load_for
from odii.post import apply_per_class_conf, merge_boxes, resolve_per_class_conf

_VALID_MERGERS = ("wbf", "nms", "soft_nms", "diou_nms")


def _normalize_tile_size(tile_size: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(tile_size, (int, np.integer)) and not isinstance(tile_size, bool):
        size = int(tile_size)
        if size <= 0:
            raise ValueError(f"tile_size must be > 0, got {tile_size!r}")
        return size, size
    if isinstance(tile_size, (tuple, list)) and len(tile_size) == 2:
        h, w = tile_size
        if (
            isinstance(h, (int, np.integer))
            and not isinstance(h, bool)
            and isinstance(w, (int, np.integer))
            and not isinstance(w, bool)
            and int(h) > 0
            and int(w) > 0
        ):
            return int(h), int(w)
    raise ValueError(
        f"tile_size must be a positive int or (height, width) pair, got {tile_size!r}"
    )


def _validate_batch_size(batch_size: int) -> int:
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, (int, np.integer))
        or int(batch_size) < 1
    ):
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
    return int(batch_size)


def _axis_starts(dim: int, tile: int, overlap: float) -> list[int]:
    """Compute tile start offsets covering ``[0, dim]`` with uniform tile size when possible."""
    if dim <= tile:
        return [0]
    stride = max(1, int(tile * (1.0 - overlap)))
    starts = list(range(0, dim - tile, stride))
    last = dim - tile
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def _compute_tile_grid(
    img: np.ndarray, tile_h: int, tile_w: int, overlap: float
) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    """Return zero-copy tile views covering ``img`` and their ``(x1, y1)`` origins."""
    h, w = img.shape[:2]
    y_starts = _axis_starts(h, tile_h, overlap)
    x_starts = _axis_starts(w, tile_w, overlap)
    tiles: list[np.ndarray] = []
    origins: list[tuple[int, int]] = []
    for y1 in y_starts:
        y2 = min(y1 + tile_h, h)
        for x1 in x_starts:
            x2 = min(x1 + tile_w, w)
            tiles.append(img[y1:y2, x1:x2])
            origins.append((x1, y1))
    return tiles, origins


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


def _drop_cut_fragments(
    passes: list[Detections],
    rects: list[tuple[float, float, float, float]],
    img_hw: tuple[int, int],
    tile_hw: tuple[int, int],
    names: list[str],
    eff_conf: float | dict,
    default_scalar_conf: float,
) -> list[Detections]:
    """Drop boxes cut by an interior tile border when another pass sees the whole object.

    ``rects[i]`` is the image rectangle ``(x1, y1, x2, y2)`` seen by ``passes[i]``.
    All drop decisions use the original boxes.
    """
    counts = [len(d) for d in passes]
    total = sum(counts)
    if total == 0:
        return passes
    h, w = img_hw
    tol_y = max(2.0, 0.005 * tile_hw[0])
    tol_x = max(2.0, 0.005 * tile_hw[1])

    boxes = np.concatenate([d.xyxy for d in passes]).astype(np.float64)
    scores = np.concatenate([d.scores for d in passes])
    cls = np.concatenate([d.class_ids for d in passes])
    pid = np.repeat(np.arange(len(passes)), counts)
    rect = np.asarray(rects, dtype=np.float64)[pid]
    x1, y1, x2, y2 = boxes.T
    rx1, ry1, rx2, ry2 = rect.T

    # Sides in order: left, top, right, bottom. Only interior tile sides can cut.
    cut = np.stack(
        [
            (rx1 > 0) & (x1 <= rx1 + tol_x),
            (ry1 > 0) & (y1 <= ry1 + tol_y),
            (rx2 < w) & (x2 >= rx2 - tol_x),
            (ry2 < h) & (y2 >= ry2 - tol_y),
        ],
        axis=1,
    )
    is_cut = cut.any(axis=1)
    area = (x2 - x1) * (y2 - y1)

    _, per_id, fallback = resolve_per_class_conf(eff_conf, names, default=default_scalar_conf)
    if per_id is None:
        thresholds = np.full(total, fallback, dtype=np.float32)
    else:
        thresholds = np.array(
            [per_id.get(int(c), fallback) for c in cls], dtype=np.float32
        )
    survives = scores >= thresholds

    ci = np.flatnonzero(is_cut & (area > 0))
    ui = np.flatnonzero(~is_cut & survives)
    if len(ci) == 0 or len(ui) == 0:
        return passes

    c, u = boxes[ci], boxes[ui]
    ix2 = np.minimum(c[:, None, 2], u[None, :, 2])
    ix1 = np.maximum(c[:, None, 0], u[None, :, 0])
    iy2 = np.minimum(c[:, None, 3], u[None, :, 3])
    iy1 = np.maximum(c[:, None, 1], u[None, :, 1])
    inter = np.clip(ix2 - ix1, 0.0, None) * np.clip(iy2 - iy1, 0.0, None)
    ok = inter > 0.5 * area[ci][:, None]
    ok &= cls[ci][:, None] == cls[ui][None, :]
    ok &= pid[ci][:, None] != pid[ui][None, :]
    # u must extend strictly past every cut side of c, measured at c's tile border.
    cut_c = cut[ci]
    rect_c = rect[ci]
    ok &= ~cut_c[:, 0:1] | (u[None, :, 0] < rect_c[:, 0:1])
    ok &= ~cut_c[:, 1:2] | (u[None, :, 1] < rect_c[:, 1:2])
    ok &= ~cut_c[:, 2:3] | (u[None, :, 2] > rect_c[:, 2:3])
    ok &= ~cut_c[:, 3:4] | (u[None, :, 3] > rect_c[:, 3:4])

    keep = np.ones(total, dtype=bool)
    keep[ci[ok.any(axis=1)]] = False
    if keep.all():
        return passes

    out: list[Detections] = []
    offset = 0
    for d, n in zip(passes, counts):
        mask = keep[offset : offset + n]
        out.append(d if mask.all() else d[mask])
        offset += n
    return out


def _translate_and_clip(
    det: Detections, ox: int, oy: int, width: int, height: int
) -> Detections:
    if len(det) == 0:
        return det
    xyxy = det.xyxy.astype(np.float32, copy=True)
    xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]] + float(ox), 0.0, float(width))
    xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]] + float(oy), 0.0, float(height))
    return Detections(xyxy, det.scores, det.class_ids, det.class_names, meta=dict(det.meta))


class TiledPipeline:
    """Wrap a detector or ``Pipeline`` to run batched tiled / sliced inference.

    With ``drop_cut_boxes`` on (the default), a tile box cut by an interior tile
    border is dropped when another pass sees the whole object.

    ``merge_iou`` is the overlap at which boxes from different passes are merged. By
    default it is the call's ``iou``, which the detector also uses for its own NMS.
    """

    def __init__(
        self,
        detector,
        tile_size: int | tuple[int, int] = 640,
        overlap: float = 0.2,
        full_image: bool = True,
        merge: str = "wbf",
        inner_conf: float | None = None,
        batch_size: int = 8,
        drop_cut_boxes: bool = True,
        merge_iou: float | None = None,
    ) -> None:
        self.tile_size = _normalize_tile_size(tile_size)
        if isinstance(overlap, bool) or not isinstance(
            overlap, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"overlap must be a real number, got {type(overlap).__name__}")
        overlap_f = float(overlap)
        if not (0.0 <= overlap_f < 1.0):
            raise ValueError(f"overlap must be in [0.0, 1.0), got {overlap!r}")
        if merge not in _VALID_MERGERS:
            raise ValueError(
                f"Invalid merge method {merge!r}. Expected one of {_VALID_MERGERS}."
            )
        if inner_conf is not None:
            if isinstance(inner_conf, bool) or not isinstance(
                inner_conf, (int, float, np.integer, np.floating)
            ):
                raise TypeError(f"inner_conf must be a real number, got {type(inner_conf).__name__}")
            inner_conf_f = float(inner_conf)
            if not (0.0 <= inner_conf_f <= 1.0):
                raise ValueError(f"inner_conf must be in [0.0, 1.0], got {inner_conf!r}")
            self.inner_conf: float | None = inner_conf_f
        else:
            self.inner_conf = None

        self.detector = detector
        self.overlap = overlap_f
        self.full_image = bool(full_image)
        self.merge = merge
        self.merge_iou = check_merge_iou(merge_iou)
        self.batch_size = _validate_batch_size(batch_size)
        if not isinstance(drop_cut_boxes, bool):
            raise TypeError(
                f"drop_cut_boxes must be a bool, got {type(drop_cut_boxes).__name__}"
            )
        self.drop_cut_boxes = drop_cut_boxes
        self._inner_supports_inner_conf = _supports_inner_conf(detector)

    @property
    def class_names(self) -> list[str]:
        return list(getattr(self.detector, "class_names", []))

    def warmup(self, n: int = 2, shape: tuple[int, int] | None = None) -> TiledPipeline:
        eff_shape = self.tile_size if shape is None else shape
        if hasattr(self.detector, "warmup"):
            self.detector.warmup(n=n, shape=eff_shape)
        return self

    def stream(self, source, **kwargs):
        """Stream frames from ``source`` through this tiled pipeline."""
        from odii.io.stream import stream as _stream

        return _stream(self, source, **kwargs)

    def track(self, source, **kwargs):
        """Stream ``source`` through this tiled pipeline and give each object an id."""
        from odii.tracking.run import track as _track

        return _track(self, source, **kwargs)

    def _resolve_params(
        self,
        conf: float | dict | None,
        iou: float | None,
        batch_size: int | None,
        inner_conf_override: float | None,
    ) -> tuple[float | dict, float, float, float, int]:
        default_conf = getattr(self.detector, "conf", 0.5)
        eff_conf = default_conf if conf is None else conf
        default_scalar_conf = (
            float(default_conf)
            if isinstance(default_conf, (int, float, np.integer, np.floating))
            and not isinstance(default_conf, bool)
            else 0.5
        )
        eff_iou = float(getattr(self.detector, "iou", 0.45) if iou is None else iou)
        eff_batch = _validate_batch_size(self.batch_size if batch_size is None else batch_size)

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

        return eff_conf, default_scalar_conf, eff_iou, eff_inner_conf, eff_batch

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
            # Use conf_type="max" because each tile sees a different spatial region;
            # averaging across all K tiles would divide edge-object scores by K.
            boxes, scores, labels, disagreement = wbf(
                boxes_list,
                scores_list,
                labels_list,
                iou_threshold=iou_threshold,
                skip_box_thr=0.0,
                conf_type="max",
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

    def _run_single(
        self,
        image,
        eff_conf: float | dict,
        default_scalar_conf: float,
        eff_iou: float,
        eff_inner_conf: float,
        eff_batch: int,
    ) -> Detections:
        detector, frame = lift_spatial(self.detector)
        offset, quality = (0.0, 0.0), None
        if frame is None:
            img = _load_for(self.detector, image)
        else:
            img, offset, quality, rejected = prepare_frame(frame, image)
            if rejected:
                return rejected_result(self.class_names, quality)
        h, w = img.shape[:2]
        tile_h, tile_w = self.tile_size
        tiles, origins = _compute_tile_grid(img, tile_h, tile_w, self.overlap)

        extra_kwargs = (
            {"_inner_conf": eff_inner_conf} if self._inner_supports_inner_conf else {}
        )
        tile_dets = detector(
            tiles, conf=eff_inner_conf, iou=eff_iou, batch_size=eff_batch, **extra_kwargs
        )
        passes: list[Detections] = [
            _translate_and_clip(det, ox, oy, w, h)
            for det, (ox, oy) in zip(tile_dets, origins)
        ]

        rects = [
            (float(ox), float(oy), float(min(ox + tile_w, w)), float(min(oy + tile_h, h)))
            for ox, oy in origins
        ]
        if self.full_image and len(tiles) > 1:
            full_det = detector(img, conf=eff_inner_conf, iou=eff_iou, **extra_kwargs)
            passes.append(_translate_and_clip(full_det, 0, 0, w, h))
            rects.append((0.0, 0.0, float(w), float(h)))

        names = self.class_names
        if not names:
            for d in passes:
                if d.class_names:
                    names = list(d.class_names)
                    break

        if self.drop_cut_boxes and len(tiles) > 1:
            passes = _drop_cut_fragments(
                passes, rects, (h, w), self.tile_size, names, eff_conf, default_scalar_conf
            )

        merge_iou = eff_iou if self.merge_iou is None else self.merge_iou
        fused = self._fuse(passes, names, iou_threshold=merge_iou)
        if quality is None:
            quality = _merge_quality_meta(passes)
        if quality is not None:
            fused.meta["quality"] = quality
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
        eff_conf, default_scalar_conf, eff_iou, eff_inner_conf, eff_batch = (
            self._resolve_params(conf, iou, batch_size, _inner_conf)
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
                    eff_batch,
                )
                for im in image
            ]
        return self._run_single(
            image,
            eff_conf,
            default_scalar_conf,
            eff_iou,
            eff_inner_conf,
            eff_batch,
        )


def tiled(detector, **kwargs) -> TiledPipeline:
    """Wrap a detector or ``Pipeline`` in a :class:`TiledPipeline`."""
    return TiledPipeline(detector, **kwargs)


__all__ = ["TiledPipeline", "tiled"]
