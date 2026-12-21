"""Minimal torch-free parity and regression harness (``odii.diff``)."""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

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


def diff(
    baseline: Detector,
    candidate: Detector,
    images: Sequence[Any],
    conf: float | None = None,
    iou: float | None = None,
    iou_match: float = 0.5,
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

        matched, only_base, only_cand = box_match(
            base_dets.xyxy,
            base_dets.class_ids,
            cand_dets.xyxy,
            cand_dets.class_ids,
            iou_threshold=iou_match,
        )

        n_matched = len(matched)
        n_only_base = len(only_base)
        n_only_cand = len(only_cand)

        if n_matched > 0:
            img_iou_sum = sum(m_iou for _, _, m_iou in matched)
            img_delta_sum = sum(
                float(cand_dets.scores[j]) - float(base_dets.scores[i])
                for i, j, _ in matched
            )
            img_mean_iou = img_iou_sum / n_matched
            img_mean_score_delta = img_delta_sum / n_matched
            iou_sum += img_iou_sum
            score_delta_sum += img_delta_sum
        elif n_only_base == 0 and n_only_cand == 0:
            img_mean_iou = 1.0
            img_mean_score_delta = 0.0
        else:
            img_mean_iou = 0.0
            img_mean_score_delta = 0.0

        total_matched += n_matched
        total_only_baseline += n_only_base
        total_only_candidate += n_only_cand
        total_baseline_ms += baseline_ms
        total_candidate_ms += candidate_ms

        image_diffs.append(
            ImageDiff(
                source=_source_label(image, idx),
                matched=n_matched,
                only_baseline=n_only_base,
                only_candidate=n_only_cand,
                mean_iou=img_mean_iou,
                mean_score_delta=img_mean_score_delta,
                baseline_ms=baseline_ms,
                candidate_ms=candidate_ms,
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

    return DiffReport(
        images=image_diffs,
        total_matched=total_matched,
        total_only_baseline=total_only_baseline,
        total_only_candidate=total_only_candidate,
        mean_iou=mean_iou,
        mean_score_delta=mean_score_delta,
        mean_baseline_ms=mean_baseline_ms,
        mean_candidate_ms=mean_candidate_ms,
    )
