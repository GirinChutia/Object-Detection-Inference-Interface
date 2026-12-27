"""Tri-state quality gate, near-miss retention, and escalation.

numpy-only at import time: importing this module never imports torch.
"""

from __future__ import annotations

import itertools
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from odii.detections import Detections
from odii.stages import Detector

_VALID_STATES = ("REJECT", "REVIEW", "ESCALATE", "ACCEPT")
_FRAME_COUNTER = itertools.count(1)


@dataclass
class TriageResult:
    """Tri-state triage decision paired with detections and retained near-misses."""

    state: str
    detections: Detections
    reasons: list[str]
    escalated: bool = False

    def __post_init__(self) -> None:
        if self.state not in _VALID_STATES:
            raise ValueError(
                f"Invalid triage state {self.state!r}; expected one of {_VALID_STATES}"
            )
        self.reasons = list(self.reasons)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this triage result."""
        out: dict[str, Any] = {
            "state": self.state,
            "reasons": list(self.reasons),
            "escalated": bool(self.escalated),
            "detections": self.detections.to_dict(),
        }
        if self.detections.near_misses is not None:
            out["near_misses"] = self.detections.near_misses.to_dict()
        return out


class QualityGate:
    """Evaluate a detector with explicit accept/review thresholds and near-miss retention.

    Parameters
    ----------
    accept_conf:
        Minimum confidence for a detection to be accepted as a primary detection.
    review_conf:
        Lower confidence threshold used to capture near-miss detections.
        Must satisfy ``0.0 <= review_conf <= accept_conf <= 1.0``.
    max_disagreement:
        Optional upper bound on ``primary.disagreement``. Values strictly above this
        threshold trigger review (or escalation if ``escalate_to`` is configured).
    escalate_to:
        Optional secondary detector invoked when near-misses or high disagreement occur
        (never invoked when input quality fails with ``REJECT``).
    review_dir:
        Optional directory where ``<frame_id>.jpg`` and ``<frame_id>.json`` are saved
        for ``REVIEW`` and ``REJECT`` outcomes.
    """

    def __init__(
        self,
        accept_conf: float,
        review_conf: float,
        max_disagreement: float | None = None,
        escalate_to: Detector | None = None,
        review_dir: str | Path | None = None,
    ) -> None:
        if not (0.0 <= review_conf <= accept_conf <= 1.0):
            raise ValueError(
                f"Expected 0.0 <= review_conf <= accept_conf <= 1.0, "
                f"got review_conf={review_conf!r}, accept_conf={accept_conf!r}"
            )
        if max_disagreement is not None and not (0.0 <= max_disagreement <= 1.0):
            raise ValueError(
                f"Expected 0.0 <= max_disagreement <= 1.0, got {max_disagreement!r}"
            )
        self.accept_conf = float(accept_conf)
        self.review_conf = float(review_conf)
        self.max_disagreement = (
            float(max_disagreement) if max_disagreement is not None else None
        )
        self.escalate_to = escalate_to
        self.review_dir = Path(review_dir) if review_dir is not None else None

    def _run_detector(
        self, detector: Detector, image: Any, iou: float | None
    ) -> Detections:
        if iou is None:
            return detector(image, conf=self.review_conf)
        return detector(image, conf=self.review_conf, iou=iou)

    def _split(self, raw_dets: Detections) -> tuple[Detections, Detections, list[str]]:
        primary = raw_dets[raw_dets.scores >= self.accept_conf]
        near_misses = raw_dets[
            (raw_dets.scores >= self.review_conf) & (raw_dets.scores < self.accept_conf)
        ]
        primary.near_misses = near_misses

        reasons: list[str] = []
        if len(near_misses) > 0:
            reasons.append(f"near_miss:{len(near_misses)}")
        if (
            self.max_disagreement is not None
            and primary.disagreement is not None
            and bool(np.any(primary.disagreement > self.max_disagreement))
        ):
            n_high = int(np.sum(primary.disagreement > self.max_disagreement))
            reasons.append(f"high_disagreement:{n_high}")
        return primary, near_misses, reasons

    def _save_review(
        self, image: Any, result: TriageResult, frame_id: str | None
    ) -> None:
        import cv2

        from odii.pipeline import read_image

        assert self.review_dir is not None
        self.review_dir.mkdir(parents=True, exist_ok=True)
        fid = (
            str(frame_id)
            if frame_id is not None
            else f"frame_{time.time_ns()}_{next(_FRAME_COUNTER):06d}"
        )
        img = read_image(image)
        img_path = self.review_dir / f"{fid}.jpg"
        if not cv2.imwrite(str(img_path), img):
            raise ValueError(f"Could not write review image to {img_path!r}")
        json_path = self.review_dir / f"{fid}.json"
        json_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    def evaluate(
        self,
        detector: Detector,
        image: Any,
        iou: float | None = None,
        frame_id: str | None = None,
    ) -> TriageResult:
        """Run ``detector`` on ``image`` and classify the result as REJECT/REVIEW/ACCEPT."""
        raw_dets = self._run_detector(detector, image, iou)
        primary, _, uncertain_reasons = self._split(raw_dets)

        quality_meta = raw_dets.meta.get("quality")
        if isinstance(quality_meta, dict) and quality_meta.get("passed") is False:
            q_reasons = quality_meta.get("reasons")
            reasons = list(q_reasons) if q_reasons else ["quality_failed"]
            result = TriageResult(
                state="REJECT",
                detections=primary,
                reasons=reasons,
                escalated=False,
            )
        elif uncertain_reasons:
            if self.escalate_to is not None:
                esc_raw = self._run_detector(self.escalate_to, image, iou)
                esc_primary, _, esc_reasons = self._split(esc_raw)
                if not esc_reasons:
                    result = TriageResult(
                        state="ACCEPT",
                        detections=esc_primary,
                        reasons=[],
                        escalated=True,
                    )
                else:
                    result = TriageResult(
                        state="REVIEW",
                        detections=esc_primary,
                        reasons=esc_reasons,
                        escalated=True,
                    )
            else:
                result = TriageResult(
                    state="REVIEW",
                    detections=primary,
                    reasons=uncertain_reasons,
                    escalated=False,
                )
        else:
            result = TriageResult(
                state="ACCEPT",
                detections=primary,
                reasons=[],
                escalated=False,
            )

        if result.state in ("REVIEW", "REJECT") and self.review_dir is not None:
            self._save_review(image, result, frame_id=frame_id)

        return result

    def __call__(
        self,
        detector: Detector,
        image: Any,
        iou: float | None = None,
        frame_id: str | None = None,
    ) -> TriageResult:
        return self.evaluate(detector, image, iou=iou, frame_id=frame_id)
