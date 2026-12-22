"""Minimal torch-free parity and regression harness (``odii.diff``)."""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .._kernels import box_match
from ..detections import Detections
from ..stages import Detector


@dataclass
class ImageDiff:
    """Per-image comparison between a baseline and candidate detector.

    ``mean_score_delta`` is ``mean(candidate_score - baseline_score)`` over
    matched pairs, so a confidence drop in the candidate is **negative**.
    """

    source: str
    matched: int
    only_baseline: int
    only_candidate: int
    mean_iou: float
    mean_score_delta: float
    baseline_ms: float
    candidate_ms: float
    #: raw detections and input, kept for the HTML report
    baseline: Detections | None = field(default=None, repr=False, compare=False)
    candidate: Detections | None = field(default=None, repr=False, compare=False)
    image: Any = field(default=None, repr=False, compare=False)


@dataclass
class DiffReport:
    """Aggregate comparison report produced by :func:`diff`.

    ``mean_score_delta`` is ``candidate_score - baseline_score`` averaged over
    all matched pairs, so a confidence drop in the candidate is **negative** and
    :meth:`assert_no_regression` checks ``-mean_score_delta > max_score_drop``.
    """

    images: list[ImageDiff]
    total_matched: int
    total_only_baseline: int
    total_only_candidate: int
    mean_iou: float
    mean_score_delta: float
    mean_baseline_ms: float
    mean_candidate_ms: float
    iou_match: float = 0.5
    #: ``{"baseline": {"pre": ms, "model": ms, "post": ms}, "candidate": {...}}``
    stage_ms: dict[str, dict[str, float]] | None = None

    def to_html(self, path: str | os.PathLike, max_gallery: int = 12) -> None:
        """Write a self-contained interactive HTML report to ``path``."""
        from .report import write_html

        write_html(self, path, max_gallery=max_gallery)

    @property
    def miss_rate(self) -> float:
        """Fraction of baseline detections unmatched in the candidate."""
        total_baseline = self.total_matched + self.total_only_baseline
        if total_baseline == 0:
            return 0.0
        return self.total_only_baseline / total_baseline

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable summary dictionary of the diff report."""
        return {
            "num_images": len(self.images),
            "total_matched": self.total_matched,
            "total_only_baseline": self.total_only_baseline,
            "total_only_candidate": self.total_only_candidate,
            "miss_rate": self.miss_rate,
            "mean_iou": self.mean_iou,
            "mean_score_delta": self.mean_score_delta,
            "mean_baseline_ms": self.mean_baseline_ms,
            "mean_candidate_ms": self.mean_candidate_ms,
        }

    def assert_no_regression(
        self,
        max_miss_rate: float = 0.05,
        max_score_drop: float = 0.05,
        min_mean_iou: float = 0.85,
    ) -> None:
        """Raise :class:`AssertionError` if any parity threshold is breached.

        ``mean_score_delta`` uses the sign convention
        ``candidate_score - baseline_score`` (negative means a drop), so the
        score-drop check compares ``-mean_score_delta > max_score_drop``.
        """
        reasons: list[str] = []
        if self.miss_rate > max_miss_rate:
            reasons.append(
                f"miss_rate {self.miss_rate:.4f} > max_miss_rate {max_miss_rate:.4f}"
            )
        score_drop = -self.mean_score_delta
        if score_drop > max_score_drop:
            reasons.append(
                f"score_drop {score_drop:.4f} (mean_score_delta {self.mean_score_delta:+.4f}) "
                f"> max_score_drop {max_score_drop:.4f}"
            )
        if self.mean_iou < min_mean_iou:
            reasons.append(
                f"mean_iou {self.mean_iou:.4f} < min_mean_iou {min_mean_iou:.4f}"
            )
        if reasons:
            raise AssertionError("Regression detected: " + "; ".join(reasons))


def _source_label(image: Any, index: int) -> str:
    if isinstance(image, (str, os.PathLike)):
        return str(image)
    return f"image_{index}"


def shared_class_ids(baseline: Detections, candidate: Detections):
    """Class ids of both sides in one name-based id space (raw ids if names are missing).

    The k-th occurrence of a repeated name matches the k-th occurrence on the other side.
    """
    if not baseline.class_names or not candidate.class_names:
        return baseline.class_ids, candidate.class_ids
    vocab: dict[Any, int] = {}

    def remap(dets: Detections) -> np.ndarray:
        keys = []
        seen: dict[str, int] = {}
        for name in dets.class_names:
            seen[name] = seen.get(name, -1) + 1
            keys.append((name, seen[name]))
        return np.array(
            [
                vocab.setdefault(keys[c] if 0 <= c < len(keys) else (f"class_{c}", 0), len(vocab))
                for c in dets.class_ids.tolist()
            ],
            dtype=np.int64,
        )

    return remap(baseline), remap(candidate)


def compare_detections(
    baseline: Detections, candidate: Detections, iou_match: float = 0.5
) -> dict[str, Any]:
    """Match two results for one image; score delta is ``candidate - baseline``."""
    base_ids, cand_ids = shared_class_ids(baseline, candidate)
    matched, only_base, only_cand = box_match(
        baseline.xyxy,
        base_ids,
        candidate.xyxy,
        cand_ids,
        iou_threshold=iou_match,
    )
    if matched:
        mean_iou = sum(m_iou for _, _, m_iou in matched) / len(matched)
        delta = sum(
            float(candidate.scores[j]) - float(baseline.scores[i]) for i, j, _ in matched
        ) / len(matched)
    else:
        mean_iou = 1.0 if not only_base and not only_cand else 0.0
        delta = 0.0
    return {
        "matched": len(matched),
        "only_baseline": len(only_base),
        "only_candidate": len(only_cand),
        "mean_iou": float(mean_iou),
        "mean_score_delta": float(delta),
    }


def diff(
    baseline: Detector,
    candidate: Detector,
    images: Sequence[Any],
    conf: float | None = None,
    iou: float | None = None,
    iou_match: float = 0.5,
    stages: bool = False,
) -> DiffReport:
    """Compare ``candidate`` against ``baseline`` across ``images``.

    This module never imports ``torch``. Per-image timing is measured with
    :func:`time.perf_counter`, and box matching uses
    :func:`odii._kernels.box_match`.

    Sign convention: ``mean_score_delta`` is ``candidate_score - baseline_score``
    (negative indicates a score drop).

    Empty edge cases:
    - Empty ``images`` list yields ``total_matched=0``, ``miss_rate=0.0``,
      ``mean_iou=1.0``, ``mean_score_delta=0.0``, and zero mean latencies.
    - When both baseline and candidate produce zero detections, ``miss_rate=0.0``,
      ``mean_iou=1.0``, and ``mean_score_delta=0.0`` so
      :meth:`DiffReport.assert_no_regression` passes.

    With ``stages=True``, ``Pipeline`` detectors are additionally timed per stage
    (one extra pass per image) for the report's latency breakdown.
    """
    call_kwargs: dict[str, Any] = {}
    if conf is not None:
        call_kwargs["conf"] = conf
    if iou is not None:
        call_kwargs["iou"] = iou

    image_diffs: list[ImageDiff] = []
    total_matched = 0
    total_only_baseline = 0
    total_only_candidate = 0
    iou_sum = 0.0
    score_delta_sum = 0.0
    total_baseline_ms = 0.0
    total_candidate_ms = 0.0

    for idx, image in enumerate(images):
        t0 = time.perf_counter()
        base_dets: Detections = baseline(image, **call_kwargs)
        baseline_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        cand_dets: Detections = candidate(image, **call_kwargs)
        candidate_ms = (time.perf_counter() - t1) * 1000.0

        cmp = compare_detections(base_dets, cand_dets, iou_match)
        n_matched = cmp["matched"]
        iou_sum += cmp["mean_iou"] * n_matched
        score_delta_sum += cmp["mean_score_delta"] * n_matched

        total_matched += n_matched
        total_only_baseline += cmp["only_baseline"]
        total_only_candidate += cmp["only_candidate"]
        total_baseline_ms += baseline_ms
        total_candidate_ms += candidate_ms

        image_diffs.append(
            ImageDiff(
                source=_source_label(image, idx),
                baseline_ms=baseline_ms,
                candidate_ms=candidate_ms,
                baseline=base_dets,
                candidate=cand_dets,
                image=image,
                **cmp,
            )
        )

    n_images = len(image_diffs)
    if total_matched > 0:
        mean_iou = iou_sum / total_matched
        mean_score_delta = score_delta_sum / total_matched
    elif total_only_baseline == 0 and total_only_candidate == 0:
        mean_iou = 1.0
        mean_score_delta = 0.0
    else:
        mean_iou = 0.0
        mean_score_delta = 0.0

    mean_baseline_ms = total_baseline_ms / n_images if n_images > 0 else 0.0
    mean_candidate_ms = total_candidate_ms / n_images if n_images > 0 else 0.0

    stage_ms: dict[str, dict[str, float]] = {}
    if stages:
        from .bench import profile_stages

        for label, detector in (("baseline", baseline), ("candidate", candidate)):
            timings = profile_stages(detector, images, conf=conf, iou=iou)
            if timings:
                stage_ms[label] = timings

    return DiffReport(
        images=image_diffs,
        total_matched=total_matched,
        total_only_baseline=total_only_baseline,
        total_only_candidate=total_only_candidate,
        mean_iou=mean_iou,
        mean_score_delta=mean_score_delta,
        mean_baseline_ms=mean_baseline_ms,
        mean_candidate_ms=mean_candidate_ms,
        iou_match=iou_match,
        stage_ms=stage_ms or None,
    )
