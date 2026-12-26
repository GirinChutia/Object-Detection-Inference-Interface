"""Native multi-model ensembling enhancer with class alignment (torch-free)."""

from __future__ import annotations

import inspect
import math
import threading
from collections.abc import Sequence

import numpy as np

from odii._kernels import wbf
from odii.detections import Detections
from odii.enhancers._chain import check_merge_iou
from odii.post import apply_per_class_conf, merge_boxes, resolve_per_class_conf

_VALID_MERGERS = ("wbf", "nms", "soft_nms", "diou_nms")


def _validate_weights(
    weights: Sequence[float] | None, n_detectors: int
) -> list[float] | None:
    if weights is None:
        return None
    out: list[float] = []
    for w in weights:
        if isinstance(w, bool) or not isinstance(
            w, (int, float, np.integer, np.floating)
        ):
            raise TypeError(
                f"weights entries must be real numbers, got {type(w).__name__}"
            )
        wf = float(w)
        if not math.isfinite(wf) or wf < 0.0:
            raise ValueError(
                f"weights entries must be finite and >= 0, got {w!r}"
            )
        out.append(wf)
    if len(out) != n_detectors:
        raise ValueError(
            f"weights length ({len(out)}) must match number of detectors ({n_detectors})."
        )
    if sum(out) <= 0.0:
        raise ValueError("weights sum must be > 0.")
    return out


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


def _supports_inner_conf(detector) -> bool:
    try:
        sig = inspect.signature(detector.__call__)
    except (TypeError, ValueError):
        return False
    return "_inner_conf" in sig.parameters


def _supports_batch_size(detector) -> bool:
    try:
        sig = inspect.signature(detector.__call__)
    except (TypeError, ValueError):
        return False
    return "batch_size" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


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


def _align_class_names(detectors: Sequence) -> tuple[list[str], dict[str, int]]:
    unified: list[str] = []
    name_to_id: dict[str, int] = {}
    for det in detectors:
        for name in getattr(det, "class_names", ()):
            if name not in name_to_id:
                name_to_id[name] = len(unified)
                unified.append(name)
    return unified, name_to_id


def _remap_detections(
    det: Detections,
    source_names: Sequence[str],
    unified_names: list[str],
    name_to_id: dict[str, int],
) -> Detections:
    if len(det) == 0:
        empty = Detections.empty(list(unified_names))
        if det.meta:
            empty.meta = dict(det.meta)
        return empty
    src = list(det.class_names) if det.class_names else list(source_names)
    if not src:
        return Detections(
            det.xyxy, det.scores, det.class_ids, list(unified_names), meta=dict(det.meta)
        )
    remapped = np.empty(len(det.class_ids), dtype=np.int64)
    for i, cid in enumerate(det.class_ids):
        cid_i = int(cid)
        if 0 <= cid_i < len(src):
            name = src[cid_i]
            if name not in name_to_id:
                name_to_id[name] = len(unified_names)
                unified_names.append(name)
            remapped[i] = name_to_id[name]
        else:
            remapped[i] = cid_i
    return Detections(det.xyxy, det.scores, remapped, list(unified_names), meta=dict(det.meta))


class EnsemblePipeline:
    """Combine multiple detectors with class-name alignment and WBF/NMS fusion.

    ``weights`` sets how much each detector counts in ``"wbf"``; the other merge
    methods don't use it. ``merge_iou`` is the overlap at which boxes from different
    detectors are merged. By default it is the call's ``iou``, which each detector
    also uses for its own NMS. ``"soft_nms"`` has no overlap
    threshold, so neither changes it.
    """

    def __init__(
        self,
        detectors: Sequence,
        weights: Sequence[float] | None = None,
        merge: str = "wbf",
        inner_conf: float | None = None,
        merge_iou: float | None = None,
    ) -> None:
        dets = list(detectors)
        if not dets:
            raise ValueError("EnsemblePipeline requires at least one detector.")
        if merge not in _VALID_MERGERS:
            raise ValueError(
                f"Invalid merge method {merge!r}. Expected one of {_VALID_MERGERS}."
            )
        self.detectors = dets
        self.weights = _validate_weights(weights, len(dets))
        self.merge = merge
        self.inner_conf = _validate_inner_conf(inner_conf)
        self.merge_iou = check_merge_iou(merge_iou)
        self._class_lock = threading.Lock()
        self._class_names, self._name_to_id = _align_class_names(dets)
        self._supports_inner = [_supports_inner_conf(d) for d in dets]
        self._supports_batch = [_supports_batch_size(d) for d in dets]

    @property
    def class_names(self) -> list[str]:
        with self._class_lock:
            return list(self._class_names)

    def warmup(self, n: int = 2, shape: tuple[int, int] | None = None) -> EnsemblePipeline:
        for det in self.detectors:
            if hasattr(det, "warmup"):
                det.warmup(n=n, shape=shape)
        return self

    def stream(self, source, **kwargs):
        """Stream frames from ``source`` through this ensemble pipeline."""
        from odii.io.stream import stream as _stream

        return _stream(self, source, **kwargs)

    def track(self, source, **kwargs):
        """Stream ``source`` through this ensemble pipeline and give each object an id."""
        from odii.tracking.run import track as _track

        return _track(self, source, **kwargs)

    def _resolve_params(
        self,
        conf: float | dict | None,
        iou: float | None,
        inner_conf_override: float | None,
    ) -> tuple[float | dict, float, float, float]:
        first = self.detectors[0]
        default_conf = getattr(first, "conf", 0.5)
        eff_conf = default_conf if conf is None else conf
        default_scalar_conf = (
            float(default_conf)
            if isinstance(default_conf, (int, float, np.integer, np.floating))
            and not isinstance(default_conf, bool)
            else 0.5
        )
        eff_iou = float(getattr(first, "iou", 0.45) if iou is None else iou)

        if inner_conf_override is not None:
            eff_inner_conf = float(inner_conf_override)
        elif self.inner_conf is not None:
            eff_inner_conf = self.inner_conf
        else:
            if isinstance(eff_conf, dict):
                with self._class_lock:
                    names = list(self._class_names)
                conf_min, _, _ = resolve_per_class_conf(
                    eff_conf, names, default=default_scalar_conf
                )
            else:
                conf_min = float(eff_conf)
            eff_inner_conf = min(conf_min, 0.1)

        return eff_conf, default_scalar_conf, eff_iou, eff_inner_conf

    def _fuse(
        self,
        passes: list[Detections],
        iou_threshold: float,
        *,
        names: list[str] | None = None,
        name_to_id: dict[str, int] | None = None,
    ) -> Detections:
        if names is None or name_to_id is None:
            with self._class_lock:
                names = list(self._class_names)
                name_to_id = dict(self._name_to_id)
        if self.merge == "wbf":
            return self._fuse_wbf(passes, names, iou_threshold, name_to_id=name_to_id)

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

    def _fuse_wbf(
        self,
        passes: list[Detections],
        names: list[str],
        iou_threshold: float,
        *,
        name_to_id: dict[str, int] | None = None,
    ) -> Detections:
        """WBF one class at a time, over only the members whose vocabulary has that class."""
        if name_to_id is None:
            with self._class_lock:
                name_to_id = dict(self._name_to_id)
        vocabs = []
        for det, result in zip(self.detectors, passes):
            own = [*getattr(det, "class_names", ())]
            # a member without names can't be ruled out for any class
            vocab = {name_to_id[n] for n in own if n in name_to_id}
            vocabs.append(vocab | set(result.class_ids.tolist()) if own else None)

        parts = []
        present = sorted({c for d in passes for c in d.class_ids.tolist()})
        for cid in present:
            known = [i for i, v in enumerate(vocabs) if v is None or cid in v]
            masks = [passes[i].class_ids == cid for i in known]
            parts.append(
                wbf(
                    [passes[i].xyxy[m] for i, m in zip(known, masks)],
                    [passes[i].scores[m] for i, m in zip(known, masks)],
                    [passes[i].class_ids[m] for i, m in zip(known, masks)],
                    weights=None if self.weights is None else [self.weights[i] for i in known],
                    iou_threshold=iou_threshold,
                    skip_box_thr=0.0,
                    conf_type="avg",
                )
            )
        if not parts:
            return Detections(class_names=names, disagreement=np.empty(0, np.float32))
        boxes, scores, labels, disagreement = (np.concatenate(col) for col in zip(*parts))
        order = np.argsort(-scores, kind="stable")
        return Detections(
            boxes[order], scores[order], labels[order], names, disagreement=disagreement[order]
        )

    def _call_member(
        self,
        idx: int,
        image,
        eff_inner_conf: float,
        eff_iou: float,
        batch_size: int | None,
    ):
        det = self.detectors[idx]
        kwargs: dict = {"conf": eff_inner_conf, "iou": eff_iou}
        if batch_size is not None and self._supports_batch[idx]:
            kwargs["batch_size"] = batch_size
        if self._supports_inner[idx]:
            kwargs["_inner_conf"] = eff_inner_conf
        return det(image, **kwargs)

    def _fuse_and_filter(
        self,
        member_dets: list[Detections],
        eff_conf: float | dict,
        default_scalar_conf: float,
        eff_iou: float,
    ) -> Detections:
        with self._class_lock:
            aligned = [
                _remap_detections(
                    d,
                    getattr(self.detectors[i], "class_names", ()),
                    self._class_names,
                    self._name_to_id,
                )
                for i, d in enumerate(member_dets)
            ]
            names = list(self._class_names)
            name_to_id = dict(self._name_to_id)
        merge_iou = eff_iou if self.merge_iou is None else self.merge_iou
        fused = self._fuse(aligned, iou_threshold=merge_iou, names=names, name_to_id=name_to_id)
        quality = _merge_quality_meta(aligned)
        if quality is not None:
            fused.meta["quality"] = quality
        return apply_per_class_conf(fused, eff_conf, default=default_scalar_conf)

    def __call__(
        self,
        image,
        conf: float | dict | None = None,
        iou: float | None = None,
        batch_size: int | None = None,
        _inner_conf: float | None = None,
    ):
        eff_conf, default_scalar_conf, eff_iou, eff_inner_conf = self._resolve_params(
            conf, iou, _inner_conf
        )
        if isinstance(image, (list, tuple)):
            if not image:
                return []
            per_member = [
                self._call_member(i, image, eff_inner_conf, eff_iou, batch_size)
                for i in range(len(self.detectors))
            ]
            return [
                self._fuse_and_filter(
                    [per_member[i][j] for i in range(len(self.detectors))],
                    eff_conf,
                    default_scalar_conf,
                    eff_iou,
                )
                for j in range(len(image))
            ]
        member_dets = [
            self._call_member(i, image, eff_inner_conf, eff_iou, batch_size)
            for i in range(len(self.detectors))
        ]
        return self._fuse_and_filter(member_dets, eff_conf, default_scalar_conf, eff_iou)


def ensemble(detectors: Sequence, **kwargs) -> EnsemblePipeline:
    """Wrap multiple detectors in an :class:`EnsemblePipeline`."""
    return EnsemblePipeline(detectors, **kwargs)


__all__ = ["EnsemblePipeline", "ensemble"]
