"""Detector accuracy on a labelled dataset: COCO metrics, an operating point, TIDE.

:func:`evaluate` runs a detector over a dataset and returns an :class:`EvalReport`. A
report can be saved as a predictions file and re-scored later with
:func:`evaluate_predictions`. Two reports on the same dataset compare with
:meth:`EvalReport.compare`. Torch-free: hotcoco is loaded only when a metric is computed.
"""

from __future__ import annotations

import inspect
import json
import math
import re
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .._kernels import box_iou
from ..detections import Detections
from ..pipeline import _load_for
from . import _coco_backend as backend
from .dataset import EvalDataset, load_dataset

_FORMAT = "odii-predictions"
_VERSION = 1
_MATCH_IOU = 0.5
_TP, _FP, _IGNORED = 1, 0, -1
_TIDE_LABELS = {
    "Cls": "Wrong class",
    "Loc": "Poor box position",
    "Both": "Wrong class and position",
    "Dupe": "Duplicate box",
    "Bkg": "Nothing there",
    "Miss": "Missed object",
}
_HEADLINE = ("AP", "AP50", "AP75", "APs", "APm", "APl", "AR100")
# Old VOC/COCO spellings. Whitespace, '_' and '-' are ignored first, which already
# covers "potted plant" and "dining table".
_SYNONYMS = {
    "aeroplane": "airplane",
    "airplane": "aeroplane",
    "motorbike": "motorcycle",
    "motorcycle": "motorbike",
    "sofa": "couch",
    "couch": "sofa",
    "tvmonitor": "tv",
    "tv": "tvmonitor",
}


@dataclass
class ImagePredictions:
    """Detections kept for one image, mapped to dataset class indices."""

    image_id: int
    boxes: np.ndarray  # (n, 4) float32 xyxy
    scores: np.ndarray  # (n,) float32
    class_ids: np.ndarray  # (n,) int64, index into the dataset's class names
    disagreement: np.ndarray | None = None  # (n,) float32, when the detector gives it


@dataclass
class EvalReport:
    """Accuracy of one detector on one dataset. See :func:`evaluate` for the fields."""

    name: str
    num_images: int
    num_annotations: int
    metrics: dict[str, float | None]
    per_class: dict[str, dict[str, Any]]
    errors: dict[str, Any]
    operating: dict[str, Any]
    ms_per_image: float
    conf: float
    iou: float
    missing_classes: list[str]
    ignored_detections: int
    disagreement: dict[str, Any] | None = None
    fingerprint: str = ""
    predictions: list[ImagePredictions] = field(default_factory=list, repr=False, compare=False)
    dataset: EvalDataset | None = field(default=None, repr=False, compare=False)

    @property
    def map(self) -> float | None:
        return self.metrics["AP"]

    @property
    def map50(self) -> float | None:
        return self.metrics["AP50"]

    def summary(self) -> dict[str, Any]:
        """JSON-ready dict of everything except the raw predictions."""
        return _plain(
            {
                "name": self.name,
                "fingerprint": self.fingerprint,
                "num_images": self.num_images,
                "num_annotations": self.num_annotations,
                "conf": self.conf,
                "iou": self.iou,
                "ms_per_image": self.ms_per_image,
                "metrics": self.metrics,
                "per_class": self.per_class,
                "errors": self.errors,
                "operating": self.operating,
                "disagreement": self.disagreement,
                "missing_classes": self.missing_classes,
                "ignored_detections": self.ignored_detections,
            }
        )

    def to_json(self) -> str:
        return json.dumps(self.summary(), indent=2, allow_nan=False)

    def to_markdown(self) -> str:
        m, op = self.metrics, self.operating
        out = [
            f"## {self.name}",
            "",
            (
                f"{self.num_images} images, {self.num_annotations} annotations, "
                f"{self.ms_per_image:.1f} ms/image (detector only), conf {self.conf:g}, "
                f"NMS IoU {self.iou:g}."
            ),
            "",
            "| Metric | Value |",
            "|---|---|",
        ]
        out += [f"| {k} | {_pct(m.get(k))} |" for k in _HEADLINE]
        out += [
            "",
            f"Operating point (conf {op['conf']:g}, IoU {_MATCH_IOU:g}):",
            "",
            "| Precision | Recall | F1 | TP | FP | FN |",
            "|---|---|---|---|---|---|",
            (
                f"| {_pct(op['precision'])} | {_pct(op['recall'])} | {_pct(op['f1'])} "
                f"| {op['tp']} | {op['fp']} | {op['fn']} |"
            ),
            "",
            "What costs accuracy (TIDE; AP50 points gained if fixed):",
            "",
            "| Error | AP50 points | Count |",
            "|---|---|---|",
        ]
        delta, counts = self.errors["delta_ap"], self.errors["counts"]
        for key, label in _TIDE_LABELS.items():
            out.append(f"| {label} | {_pts(delta.get(key))} | {counts.get(key, '')} |")
        worst = sorted(
            ((c, r) for c, r in self.per_class.items() if r["ap"] is not None),
            key=lambda item: (item[1]["ap"], item[0]),
        )[:10]
        if worst:
            out += [
                "",
                "Worst 10 classes by AP:",
                "",
                "| Class | AP | Precision | Recall | GT |",
                "|---|---|---|---|---|",
            ]
            out += [
                f"| {_cell(c)} | {_pct(r['ap'])} | {_pct(r['precision'])} "
                f"| {_pct(r['recall'])} | {r['gt']} |"
                for c, r in worst
            ]
        if self.disagreement is not None:
            d = self.disagreement
            out += [
                "",
                (
                    f"Disagreement, over operating-point TP ({d['tp']}) and FP ({d['fp']}) "
                    f"detections. AUROC for finding FP: disagreement "
                    f"{_auc(d['auroc_disagreement'])}, plain confidence "
                    f"{_auc(d['auroc_confidence'])}."
                ),
            ]
        if self.missing_classes:
            out += ["", f"No detector class for: {', '.join(self.missing_classes)} (zero AP)."]
        if self.ignored_detections:
            out += ["", f"{self.ignored_detections} detections dropped: class not in dataset."]
        return "\n".join(out) + "\n"

    def save_predictions(self, path: str | Path) -> None:
        """Write the predictions as JSON. :func:`evaluate_predictions` re-scores this file."""
        doc = {
            "format": _FORMAT,
            "version": _VERSION,
            "name": self.name,
            "conf": self.conf,
            "iou": self.iou,
            "dataset_fingerprint": self.fingerprint,
            "class_names": list(self.dataset.class_names) if self.dataset else [],
            "ms_per_image": self.ms_per_image,
            "missing_classes": self.missing_classes,
            "ignored_detections": self.ignored_detections,
            "images": [
                {
                    "id": int(p.image_id),
                    "boxes": p.boxes.astype(np.float32).tolist(),
                    "scores": p.scores.astype(np.float32).tolist(),
                    "class_ids": p.class_ids.astype(np.int64).tolist(),
                    "disagreement": None
                    if p.disagreement is None
                    else p.disagreement.astype(np.float32).tolist(),
                }
                for p in self.predictions
            ],
        }
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(doc), encoding="utf-8")

    def compare(
        self, baseline: EvalReport, n_bootstrap: int = 1000, seed: int = 0
    ) -> EvalComparison:
        """Compare this report (the candidate) with ``baseline`` on the same dataset."""
        if baseline.fingerprint != self.fingerprint or self.dataset is None:
            raise ValueError(
                "reports come from different datasets; compare needs the same dataset"
            )
        if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, (int, np.integer)):
            raise TypeError(f"n_bootstrap must be an int >= 0, got {n_bootstrap!r}")
        if n_bootstrap < 0:
            raise ValueError(f"n_bootstrap must be an int >= 0, got {n_bootstrap!r}")
        res = backend.compare(
            _gt_dict(self.dataset),
            _pred_dicts(baseline.predictions),
            _pred_dicts(self.predictions),
            n_bootstrap=int(n_bootstrap),
            seed=int(seed),
        )
        return EvalComparison(
            baseline_name=baseline.name,
            candidate_name=self.name,
            baseline_metrics=res["baseline"],
            candidate_metrics=res["candidate"],
            deltas=res["deltas"],
            ci=res["ci"],
            n_bootstrap=int(n_bootstrap),
            num_images=len(self.dataset.images),
            fingerprint=self.fingerprint,
        )


@dataclass
class EvalComparison:
    """Candidate minus baseline on one dataset. Deltas are candidate - baseline."""

    baseline_name: str
    candidate_name: str
    baseline_metrics: dict[str, float | None]
    candidate_metrics: dict[str, float | None]
    deltas: dict[str, float | None]
    ci: dict[str, dict[str, float | None] | None] | None
    n_bootstrap: int
    num_images: int
    fingerprint: str = ""

    def significant(self, metric: str = "AP") -> bool | None:
        """True when the bootstrap interval for ``metric`` excludes 0; None without a CI."""
        if self.ci is None:
            return None
        if metric not in self.ci:
            raise ValueError(f"unknown metric {metric!r}; expected one of {sorted(self.ci)}")
        entry = self.ci[metric]
        if entry is None:
            return None
        return entry["lower"] > 0.0 or entry["upper"] < 0.0

    def assert_no_regression(self, max_ap_drop: float = 0.01) -> None:
        """Raise AssertionError if AP fell by more than ``max_ap_drop`` (0-1 scale)."""
        delta = self.deltas.get("AP")
        if delta is None:
            raise AssertionError("AP is undefined on one side; cannot check for a regression")
        if delta < -max_ap_drop:
            raise AssertionError(
                f"AP dropped by {-delta:.4f} ({self.baseline_name} -> {self.candidate_name}), "
                f"more than max_ap_drop={max_ap_drop:.4f}"
            )

    def summary(self) -> dict[str, Any]:
        return _plain(
            {
                "baseline": self.baseline_name,
                "candidate": self.candidate_name,
                "fingerprint": self.fingerprint,
                "num_images": self.num_images,
                "baseline_metrics": self.baseline_metrics,
                "candidate_metrics": self.candidate_metrics,
                "deltas": self.deltas,
                "ci": self.ci,
                "n_bootstrap": self.n_bootstrap,
            }
        )

    def to_json(self) -> str:
        return json.dumps(self.summary(), indent=2, allow_nan=False)

    def to_markdown(self) -> str:
        lines = [
            f"## {self.candidate_name} vs {self.baseline_name}",
            "",
            f"{self.num_images} images.",
            "",
            "| Metric | Baseline | Candidate | Delta (points) | 95% CI (points) |",
            "|---|---|---|---|---|",
        ]
        for key in _HEADLINE:
            entry = None if self.ci is None else self.ci.get(key)
            interval = (
                "n/a"
                if entry is None
                else f"[{_pts(entry['lower'])}, {_pts(entry['upper'])}]"
            )
            lines.append(
                f"| {key} | {_pct(self.baseline_metrics.get(key))} "
                f"| {_pct(self.candidate_metrics.get(key))} "
                f"| {_signed(self.deltas.get(key))} | {interval} |"
            )
        lines.append("")
        sig = self.significant("AP") if self.ci is not None else None
        if self.ci is None:
            lines.append("AP: no interval (n_bootstrap=0), so no verdict.")
        elif sig is None:
            lines.append("AP: undefined on one side, so no verdict.")
        elif sig:
            better = "better" if self.deltas["AP"] > 0 else "worse"
            lines.append(f"AP: candidate is {better}; the interval excludes 0.")
        else:
            lines.append("AP: no clear difference; the interval includes 0.")
        lines += [
            "",
            (
                "The interval treats images as independent. Video frames are correlated, so "
                "the interval is too narrow for video."
            ),
        ]
        return "\n".join(lines) + "\n"


def evaluate(
    detector: Any,
    dataset: EvalDataset | str | Path,
    *,
    images_dir: str | Path | None = None,
    conf: float = 0.001,
    iou: float = 0.65,
    batch_size: int = 8,
    operating_conf: float = 0.5,
    class_map: dict[str, str] | None = None,
    name: str | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> EvalReport:
    """Score ``detector`` on ``dataset`` (a COCO .json, a YOLO .yaml or folder, or EvalDataset).

    ``conf`` must stay low (the default 0.001) so mAP sees the whole precision-recall
    curve. Raising it cuts the low-score tail and lowers AP. ``operating_conf`` only sets
    the operating point (precision, recall, F1) and the disagreement check.

    Detector classes are matched to dataset classes by name, never by index: ``class_map``
    first, then exact names, then names ignoring case, spaces, ``_`` and ``-``, then old
    VOC/COCO spellings (airplane/aeroplane, couch/sofa, ...). A detector can be any callable.
    With a ``batch_size`` keyword it gets lists of images; otherwise it gets one image at a
    time as ``detector(image, conf=, iou=)``.
    """
    _check_settings(conf, iou, batch_size, operating_conf)
    if progress is not None and not callable(progress):
        raise TypeError("progress must be a callable(done, total) or None")
    ds = load_dataset(dataset, images_dir=images_dir)
    mapper = _ClassMapper(ds.class_names, class_map)
    det_names = _declared_names(detector)
    if det_names:
        _check_names(mapper, det_names, class_map, ds.class_names)
    run_name = name or _detector_name(detector)

    total = len(ds.images)
    preds: list[ImagePredictions] = []
    seen = set(det_names)
    ignored = 0
    detect_s = 0.0
    warned_no_names = False
    for start in range(0, total, batch_size):
        chunk = ds.images[start : start + batch_size]
        arrays = [_load_checked(detector, im) for im in chunk]
        t0 = time.perf_counter()
        results = _run_detector(detector, arrays, conf, iou, batch_size)
        detect_s += time.perf_counter() - t0
        for im, det in zip(chunk, results):
            if not isinstance(det, Detections):
                raise TypeError(f"detector returned {type(det).__name__}, expected Detections")
            names = list(det.class_names) or det_names
            if not names and len(det) and not warned_no_names:
                warnings.warn(
                    "detector gives no class names; using its class ids as dataset class "
                    "indices",
                    stacklevel=2,
                )
                warned_no_names = True
            seen.update(names)
            ids = _dataset_ids(det, names, mapper, len(ds.class_names), im.path)
            keep = ids >= 0
            ignored += int((~keep).sum())
            dis = None if det.disagreement is None else det.disagreement[keep]
            preds.append(
                ImagePredictions(
                    image_id=int(im.id),
                    boxes=det.xyxy[keep],
                    scores=det.scores[keep],
                    class_ids=ids[keep],
                    disagreement=dis,
                )
            )
        if progress is not None:
            progress(min(start + len(chunk), total), total)

    if seen:
        _check_names(mapper, sorted(seen), class_map, ds.class_names)
    covered = {mapper.index(n) for n in seen} - {None}
    missing = [n for i, n in enumerate(ds.class_names) if seen and i not in covered]
    if missing:
        warnings.warn(
            f"{len(missing)} dataset classes have no detector class and count as zero AP: "
            f"{', '.join(missing[:10])}",
            stacklevel=2,
        )
    return _build_report(
        ds,
        preds,
        name=run_name,
        conf=float(conf),
        iou=float(iou),
        ms_per_image=detect_s * 1000.0 / total if total else 0.0,
        missing_classes=missing,
        ignored_detections=ignored,
        operating_conf=float(operating_conf),
    )


def _detector_name(detector) -> str:
    """The model's name, also behind tiling, TTA and ensembles."""
    name = getattr(detector, "model_name", None) or getattr(detector, "__name__", None)
    if name:
        return name
    kind = {"TiledPipeline": "tiled", "TTAPipeline": "tta", "EnsemblePipeline": "ensemble"}.get(
        type(detector).__name__
    )
    if kind == "ensemble":
        return f"{kind}({', '.join(_detector_name(d) for d in detector.detectors)})"
    if kind:
        return f"{kind}({_detector_name(detector.detector)})"
    return type(detector).__name__


def evaluate_predictions(
    path: str | Path,
    dataset: EvalDataset | str | Path,
    *,
    images_dir: str | Path | None = None,
    operating_conf: float = 0.5,
) -> EvalReport:
    """Re-score a predictions file written by :meth:`EvalReport.save_predictions`."""
    if not 0.0 <= operating_conf <= 1.0:
        raise ValueError(f"operating_conf must be in [0, 1], got {operating_conf!r}")
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path}: not valid JSON ({exc})") from exc
    if not isinstance(doc, dict) or doc.get("format") != _FORMAT or doc.get("version") != _VERSION:
        raise ValueError(
            f"{path}: not an {_FORMAT} version {_VERSION} file; re-run evaluate to create one"
        )
    ds = load_dataset(dataset, images_dir=images_dir)
    if doc.get("dataset_fingerprint") != ds.fingerprint:
        raise ValueError(f"{path}: predictions were made on a different dataset")
    if list(doc.get("class_names", [])) != list(ds.class_names):
        raise ValueError(f"{path}: class names differ from the dataset")
    try:
        if operating_conf < float(doc["conf"]):
            # the file has no detections below its own conf, so recall would be understated
            raise ValueError(
                f"{path}: saved with conf={doc['conf']}, so operating_conf cannot be lower, "
                f"got {operating_conf!r}"
            )
        ordered = _ordered_predictions(doc, ds)
        return _build_report(
            ds,
            ordered,
            name=str(doc["name"]),
            conf=float(doc["conf"]),
            iou=float(doc["iou"]),
            ms_per_image=float(doc["ms_per_image"]),
            missing_classes=[str(n) for n in doc["missing_classes"]],
            ignored_detections=int(doc["ignored_detections"]),
            operating_conf=float(operating_conf),
        )
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"{path}: malformed predictions file ({exc!r})") from exc


def _ordered_predictions(doc: dict, ds: EvalDataset) -> list[ImagePredictions]:
    n_classes = len(ds.class_names)
    by_id: dict[int, ImagePredictions] = {}
    for entry in doc["images"]:
        image_id = int(entry["id"])
        if image_id in by_id:
            raise ValueError(f"image id {image_id} appears twice in the predictions file")
        boxes = np.asarray(entry["boxes"], dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(entry["scores"], dtype=np.float32).reshape(-1)
        class_ids = np.asarray(entry["class_ids"], dtype=np.int64).reshape(-1)
        if len(scores) != len(boxes) or len(class_ids) != len(boxes):
            raise ValueError(f"image id {image_id}: boxes, scores and class_ids differ in length")
        if len(class_ids) and (class_ids.min() < 0 or class_ids.max() >= n_classes):
            raise ValueError(f"image id {image_id}: class index outside the dataset's classes")
        dis = entry.get("disagreement")
        by_id[image_id] = ImagePredictions(
            image_id=image_id,
            boxes=boxes,
            scores=scores,
            class_ids=class_ids,
            disagreement=None if dis is None else np.asarray(dis, dtype=np.float32).reshape(-1),
        )
    known = {im.id for im in ds.images}
    unknown = sorted(set(by_id) - known)
    if unknown:
        raise ValueError(f"predictions refer to image ids not in the dataset: {unknown[:5]}")
    missing = [im.id for im in ds.images if im.id not in by_id]
    if missing:
        raise ValueError(f"predictions cover no image id {missing[0]} ({len(missing)} missing)")
    return [by_id[im.id] for im in ds.images]


def _build_report(
    ds: EvalDataset,
    preds: Sequence[ImagePredictions],
    *,
    name: str,
    conf: float,
    iou: float,
    ms_per_image: float,
    missing_classes: list[str],
    ignored_detections: int,
    operating_conf: float,
) -> EvalReport:
    names = list(ds.class_names)
    ev = backend.evaluate(_gt_dict(ds), _pred_dicts(preds))
    ap_by_index = {int(k): v for k, v in backend.per_class_ap(ev).items()}
    tp, fp, gt, dis, dis_is_fp, dis_drop = _operating_point(ds, preds, operating_conf)

    per_class = {
        cname: _class_row(ap_by_index.get(i), int(tp[i]), int(fp[i]), int(gt[i]))
        for i, cname in enumerate(names)
    }
    tp_t, fp_t, gt_t = int(tp.sum()), int(fp.sum()), int(gt.sum())
    precision = _ratio(tp_t, tp_t + fp_t)
    recall = _ratio(tp_t, gt_t)
    operating = {
        "conf": operating_conf,
        "iou_match": _MATCH_IOU,
        "precision": precision,
        "recall": recall,
        "f1": _f1(precision, recall),
        "tp": tp_t,
        "fp": fp_t,
        "fn": gt_t - tp_t,
    }
    # Only when every image that has detections also has a disagreement value.
    with_boxes = [p for p in preds if len(p.scores)]
    disagreement = None
    if with_boxes and all(p.disagreement is not None for p in with_boxes):
        disagreement = {
            "tp": int((~dis_is_fp).sum()),
            "fp": int(dis_is_fp.sum()),
            "auroc_disagreement": _auroc(dis[dis_is_fp], dis[~dis_is_fp]),
            "auroc_confidence": _auroc(dis_drop[dis_is_fp], dis_drop[~dis_is_fp]),
        }
    return EvalReport(
        name=name,
        num_images=len(ds.images),
        num_annotations=ds.num_annotations,
        metrics=backend.metrics(ev),
        per_class=per_class,
        errors=backend.tide_errors(ev),
        operating=operating,
        ms_per_image=float(ms_per_image),
        conf=conf,
        iou=iou,
        missing_classes=list(missing_classes),
        ignored_detections=int(ignored_detections),
        disagreement=disagreement,
        fingerprint=ds.fingerprint,
        predictions=list(preds),
        dataset=ds,
    )


def _class_row(ap: float | None, tp: int, fp: int, gt: int) -> dict[str, Any]:
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, gt)
    return {
        "ap": ap,
        "precision": precision,
        "recall": recall,
        "f1": _f1(precision, recall),
        "tp": tp,
        "fp": fp,
        "fn": gt - tp,
        "gt": gt,
    }


def _operating_point(
    ds: EvalDataset, preds: Sequence[ImagePredictions], operating_conf: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-class TP, FP and non-crowd GT counts at ``operating_conf``, plus disagreement rows."""
    n = len(ds.class_names)
    tp = np.zeros(n, dtype=np.int64)
    fp = np.zeros(n, dtype=np.int64)
    gt = np.zeros(n, dtype=np.int64)
    dis: list[np.ndarray] = []
    dis_is_fp: list[np.ndarray] = []
    dis_drop: list[np.ndarray] = []
    for im, pred in zip(ds.images, preds):
        gt += np.bincount(im.class_ids[~im.crowd], minlength=n)
        keep = pred.scores >= operating_conf
        d_cls = pred.class_ids[keep]
        d_scores = pred.scores[keep]
        status = _match_image(
            im.boxes, im.class_ids, im.crowd, pred.boxes[keep].astype(np.float64), d_cls, d_scores
        )
        tp += np.bincount(d_cls[status == _TP], minlength=n)
        fp += np.bincount(d_cls[status == _FP], minlength=n)
        if pred.disagreement is not None:
            judged = status != _IGNORED
            dis.append(pred.disagreement[keep][judged].astype(np.float64))
            dis_is_fp.append(status[judged] == _FP)
            dis_drop.append(1.0 - d_scores[judged].astype(np.float64))
    return (
        tp,
        fp,
        gt,
        _concat(dis, np.float64),
        _concat(dis_is_fp, bool),
        _concat(dis_drop, np.float64),
    )


def _match_image(
    gt_boxes: np.ndarray,
    gt_cls: np.ndarray,
    gt_crowd: np.ndarray,
    d_boxes: np.ndarray,
    d_cls: np.ndarray,
    d_scores: np.ndarray,
) -> np.ndarray:
    """Greedy one-to-one matching, highest score first, COCO style.

    Returns per detection: ``_TP``, ``_FP`` or ``_IGNORED`` (overlaps a crowd box).
    """
    status = np.full(len(d_boxes), _FP, dtype=np.int8)
    if len(d_boxes) == 0 or len(gt_boxes) == 0:
        return status
    ious = box_iou(d_boxes, gt_boxes)
    same = d_cls[:, None] == gt_cls[None, :]
    ioa = _overlap_over_det(d_boxes, gt_boxes) if gt_crowd.any() else None
    used = np.zeros(len(gt_boxes), dtype=bool)
    for i in np.argsort(-d_scores, kind="stable"):
        cand = np.where(same[i] & ~gt_crowd & ~used, ious[i], -1.0)
        j = int(np.argmax(cand))
        if cand[j] >= _MATCH_IOU:
            used[j] = True
            status[i] = _TP
            continue
        crowd = same[i] & gt_crowd
        if ioa is not None and crowd.any() and ioa[i, crowd].max() >= _MATCH_IOU:
            status[i] = _IGNORED
    return status


def _overlap_over_det(det: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Intersection divided by the detection's own area (crowd rule), shape (n_det, n_gt)."""
    lt = np.maximum(det[:, None, :2], gt[None, :, :2])
    rb = np.minimum(det[:, None, 2:], gt[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]
    area = np.clip(det[:, 2] - det[:, 0], 0.0, None) * np.clip(det[:, 3] - det[:, 1], 0.0, None)
    return inter / np.where(area > 0.0, area, 1.0)[:, None]


def _auroc(positives: np.ndarray, negatives: np.ndarray) -> float | None:
    """Probability a random positive outranks a random negative; ties count half.

    None when either side is empty.
    """
    pos = np.asarray(positives, dtype=np.float64).reshape(-1)
    neg = np.asarray(negatives, dtype=np.float64).reshape(-1)
    if pos.size == 0 or neg.size == 0:
        return None
    values = np.concatenate([pos, neg])
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    # 1-based ranks; a tied group shares the mean of its positions
    avg_rank = np.cumsum(counts) - (counts - 1) / 2.0
    rank_sum = avg_rank[inverse][: pos.size].sum()
    n_pos, n_neg = pos.size, neg.size
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


class _ClassMapper:
    """Dataset class index for a detector class name, or None when there is none."""

    def __init__(self, class_names: Sequence[str], class_map: dict[str, str] | None):
        self._names = list(class_names)
        self._exact: dict[str, int] = {}
        self._normalized: dict[str, list[int]] = {}
        for i, name in enumerate(self._names):
            self._exact.setdefault(name, i)
            self._normalized.setdefault(_normalize(name), []).append(i)
        self._explicit: dict[str, int] = {}
        for det_name, ds_name in (class_map or {}).items():
            if ds_name not in self._exact:
                raise ValueError(
                    f"class_map maps {det_name!r} to {ds_name!r}, which is not a dataset class"
                )
            self._explicit[det_name] = self._exact[ds_name]
        self._cache: dict[str, int | None] = {}

    def index(self, det_name: str) -> int | None:
        if det_name not in self._cache:
            self._cache[det_name] = self._lookup(det_name)
        return self._cache[det_name]

    def _lookup(self, det_name: str) -> int | None:
        if det_name in self._explicit:
            return self._explicit[det_name]
        if det_name in self._exact:
            return self._exact[det_name]
        key = _normalize(det_name)
        hits = self._normalized.get(key) or self._normalized.get(_SYNONYMS.get(key, ""), [])
        if not hits:
            return None
        if len(hits) > 1:
            names = [self._names[i] for i in hits]
            raise ValueError(f"detector class {det_name!r} matches several dataset classes {names}")
        return hits[0]


def _normalize(name: str) -> str:
    return re.sub(r"[\s_\-]+", "", name).lower()


def _check_names(
    mapper: _ClassMapper,
    det_names: Sequence[str],
    class_map: dict[str, str] | None,
    ds_names: Sequence[str],
) -> None:
    unknown = [k for k in (class_map or {}) if k not in det_names]
    if unknown:
        raise ValueError(f"class_map keys are not detector classes: {unknown[:5]}")
    if not any(mapper.index(n) is not None for n in det_names):
        raise ValueError(
            "no class in common between detector and dataset: "
            f"detector has {list(det_names)[:5]}, dataset has {list(ds_names)[:5]}"
        )


def _dataset_ids(
    det: Detections, names: Sequence[str], mapper: _ClassMapper, n_classes: int, source: Path
) -> np.ndarray:
    """Dataset class index per detection; -1 where the dataset has no such class."""
    cls = det.class_ids
    if cls.size == 0:
        return cls.astype(np.int64)
    if not names:
        bad = (cls < 0) | (cls >= n_classes)
        if bad.any():
            raise ValueError(
                f"{source}: class id {int(cls[bad][0])} is outside the dataset's "
                f"{n_classes} classes"
            )
        return cls.astype(np.int64)
    bad = (cls < 0) | (cls >= len(names))
    if bad.any():
        raise ValueError(
            f"{source}: class id {int(cls[bad][0])} has no name; the detector gave "
            f"{len(names)} class names"
        )
    lut = np.array(
        [-1 if mapper.index(n) is None else mapper.index(n) for n in names], dtype=np.int64
    )
    return lut[cls]


def _check_settings(conf: float, iou: float, batch_size: int, operating_conf: float) -> None:
    if not 0.0 <= conf <= operating_conf <= 1.0:
        raise ValueError(
            f"need 0 <= conf <= operating_conf <= 1, got conf={conf!r}, "
            f"operating_conf={operating_conf!r}"
        )
    if not 0.0 < iou <= 1.0:
        raise ValueError(f"iou must be in (0, 1], got {iou!r}")
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)):
        raise TypeError(f"batch_size must be an int >= 1, got {batch_size!r}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be an int >= 1, got {batch_size!r}")


def _declared_names(detector: Any) -> list[str]:
    names = getattr(detector, "class_names", None)
    return [str(n) for n in names] if names else []


def _load_checked(detector: Any, im: Any) -> np.ndarray:
    arr = _load_for(detector, im.path)
    h, w = arr.shape[:2]
    if (w, h) != (im.width, im.height):
        raise ValueError(
            f"{im.path}: decoded as {w}x{h} but the dataset says {im.width}x{im.height}; "
            "the ground-truth boxes would be in the wrong place"
        )
    return arr


def _run_detector(
    detector: Any, arrays: list[np.ndarray], conf: float, iou: float, batch_size: int
) -> list[Any]:
    if _takes_batch(detector):
        out = detector(arrays, conf=conf, iou=iou, batch_size=batch_size)
        if not isinstance(out, (list, tuple)) or len(out) != len(arrays):
            raise TypeError("a batched detector must return one result per image in the batch")
        return list(out)
    return [detector(arr, conf=conf, iou=iou) for arr in arrays]


def _takes_batch(detector: Any) -> bool:
    try:
        params = inspect.signature(detector).parameters
    except (TypeError, ValueError):
        return False
    return "batch_size" in params


def _gt_dict(ds: EvalDataset) -> dict[str, Any]:
    gt = ds.to_coco_dict()
    # hotcoco keys per-class AP by category name; unique internal names avoid collisions
    for cat in gt["categories"]:
        cat["name"] = str(int(cat["id"]) - 1)
    return gt


def _pred_dicts(preds: Sequence[ImagePredictions]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for p in preds:
        if len(p.scores) == 0:
            continue
        b = p.boxes.astype(np.float64)
        xywh = np.column_stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]])
        image_id = int(p.image_id)
        out.extend(
            {"image_id": image_id, "category_id": c, "bbox": box, "score": s}
            for box, c, s in zip(
                xywh.tolist(), (p.class_ids + 1).tolist(), p.scores.astype(np.float64).tolist()
            )
        )
    return out


def _concat(parts: list[np.ndarray], dtype: type) -> np.ndarray:
    return np.concatenate(parts) if parts else np.zeros(0, dtype=dtype)


def _ratio(num: float, den: float) -> float | None:
    return float(num) / float(den) if den > 0 else None


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _plain(value: Any) -> Any:
    """Plain Python types, with NaN and infinity turned into None."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100.0 * value:.1f}"


def _pts(value: float | None) -> str:
    return "n/a" if value is None else f"{100.0 * value:.1f}"


def _signed(value: float | None) -> str:
    if value is None:
        return "n/a"
    points = round(100.0 * value, 1) + 0.0  # + 0.0 turns -0.0 into 0.0
    return f"{points:+.1f}" if points else "0.0"


def _auc(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|")


__all__ = [
    "EvalComparison",
    "EvalReport",
    "ImagePredictions",
    "evaluate",
    "evaluate_predictions",
]
