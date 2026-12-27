"""Shadow mode: serve the primary detector, compare a candidate in the background (torch-free)."""

from __future__ import annotations

import json
import math
import queue
import random
import threading
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..detections import Detections
from ..eval.diff import compare_detections
from ..pipeline import read_image

if TYPE_CHECKING:
    from typing_extensions import Self

_STOP = object()
_LOG_NAME = "drift.jsonl"


def _device_types(detector: Any) -> set[str]:
    """Accelerator device types used by ``detector``, looking through enhancers."""
    device = getattr(detector, "device", None)
    if device is not None:
        return {str(getattr(device, "type", device)).split(":")[0]}
    out: set[str] = set()
    inner = getattr(detector, "detector", None)
    if inner is not None and inner is not detector:
        out |= _device_types(inner)
    for d in getattr(detector, "detectors", None) or []:
        out |= _device_types(d)
    return out


def _snapshot(det: Detections) -> Detections:
    """Copy the arrays so later in-place edits by the caller don't skew the comparison."""
    return Detections(
        det.xyxy.copy(),
        det.scores.copy(),
        det.class_ids.copy(),
        list(det.class_names),
        track_ids=None if det.track_ids is None else det.track_ids.copy(),
    )


class ShadowPipeline:
    """Return ``primary``'s detections and log how ``candidate`` differs from them.

    ``candidate`` runs on one daemon thread fed by a bounded queue. When the queue is
    full the frame is dropped and counted, so ``primary`` is never blocked by a slow
    candidate. Candidate and logging failures are counted, never raised to the caller.
    Call :meth:`close` (or use as a context manager) to drain the queue before exit.
    """

    def __init__(
        self,
        primary,
        candidate,
        log_dir: str | Path,
        sample_rate: float = 1.0,
        max_queue: int = 4,
        iou_match: float = 0.5,
        seed: int | None = None,
    ) -> None:
        if not (isinstance(sample_rate, (int, float)) and math.isfinite(sample_rate)) or not (
            0.0 <= sample_rate <= 1.0
        ):
            raise ValueError(f"sample_rate must be in [0.0, 1.0], got {sample_rate!r}")
        if not isinstance(max_queue, int) or isinstance(max_queue, bool) or max_queue < 1:
            raise ValueError(f"max_queue must be an integer >= 1, got {max_queue!r}")
        self.primary = primary
        self.candidate = candidate
        self.sample_rate = float(sample_rate)
        self.iou_match = float(iou_match)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / _LOG_NAME

        shared = _device_types(primary) & _device_types(candidate) & {"cuda", "mps"}
        if shared:
            warnings.warn(
                f"odii.shadow: primary and candidate both run on {min(shared)!r}; the "
                "background candidate will compete with the primary and raise its latency. "
                "Load the candidate with device='cpu' or on a separate device.",
                RuntimeWarning,
                stacklevel=3,
            )

        self._rng = random.Random(seed)
        self._lock = threading.Lock()
        self._counts = {"frames": 0, "sampled_out": 0, "dropped": 0, "processed": 0, "errors": 0}
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max_queue)
        self._closed = False
        self._worker = threading.Thread(target=self._run, name="odii-shadow", daemon=True)
        self._worker.start()

    # -- Detector protocol -------------------------------------------------

    @property
    def class_names(self) -> list[str]:
        return list(getattr(self.primary, "class_names", []))

    @property
    def conf(self):
        return getattr(self.primary, "conf", 0.5)

    @property
    def iou(self):
        return getattr(self.primary, "iou", 0.45)

    @property
    def pre_hooks(self):
        """Primary's hooks, so ``stream()`` and ``serve`` load images the way it needs."""
        return getattr(self.primary, "pre_hooks", None)

    def warmup(self, n: int = 2, shape: tuple[int, int] | None = None) -> ShadowPipeline:
        for det in (self.primary, self.candidate):
            if hasattr(det, "warmup"):
                det.warmup(n=n, shape=shape)
        return self

    def stream(self, source, **kwargs):
        """Stream frames from ``source`` through the primary, shadowing each one."""
        from ..io.stream import stream as _stream

        return _stream(self, source, **kwargs)

    def track(self, source, **kwargs):
        """Stream ``source`` through the primary, shadowing and tracking it."""
        from ..tracking.run import track as _track

        return _track(self, source, **kwargs)

    def __call__(self, image, conf=None, iou=None, batch_size: int = 8):
        call_kwargs: dict[str, Any] = {}
        if conf is not None:
            call_kwargs["conf"] = conf
        if iou is not None:
            call_kwargs["iou"] = iou

        is_batch = isinstance(image, (list, tuple))
        t0 = time.perf_counter()
        if is_batch:
            result = self.primary(image, batch_size=batch_size, **call_kwargs)
        else:
            result = self.primary(image, **call_kwargs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        images = list(image) if is_batch else [image]
        results = result if is_batch else [result]
        per_image_ms = elapsed_ms / max(len(images), 1)
        for im, det in zip(images, results):
            self._submit(im, det, call_kwargs, per_image_ms)
        return result

    # -- background worker -------------------------------------------------

    def _bump(self, key: str) -> None:
        with self._lock:
            self._counts[key] += 1

    def _submit(self, image, det: Detections, call_kwargs: dict, primary_ms: float) -> None:
        with self._lock:
            index = self._counts["frames"]
            self._counts["frames"] += 1
            if self._rng.random() >= self.sample_rate:
                self._counts["sampled_out"] += 1
                return
            if self._closed or self._queue.full():
                self._counts["dropped"] += 1
                return
        # copy only once we expect to enqueue: callers (stream, cameras) may reuse buffers
        if isinstance(image, (str, Path)):
            source, payload = str(image), image
        else:
            source = f"frame_{index}"
            payload = image.copy() if isinstance(image, (np.ndarray,)) else read_image(image).copy()
        item = (index, source, payload, _snapshot(det), dict(call_kwargs), primary_ms)
        # recheck under the lock close() sets _closed with: nothing may follow _STOP
        with self._lock:
            if self._closed:
                self._counts["dropped"] += 1
                return
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                self._counts["dropped"] += 1

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is _STOP:
                    return
                self._process(*item)
            finally:
                self._queue.task_done()

    def _process(self, index, source, image, primary_dets, call_kwargs, primary_ms) -> None:
        record: dict[str, Any] = {
            "time": datetime.now(timezone.utc).isoformat(),
            "index": index,
            "source": source,
            "primary_ms": round(primary_ms, 3),
        }
        ok = True
        try:
            t0 = time.perf_counter()
            cand = self.candidate(image, **call_kwargs)
            record["candidate_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            record.update(compare_detections(primary_dets, cand, self.iou_match))
        except Exception as exc:  # noqa: BLE001 - a broken candidate must not kill the worker
            ok = False
            record["error"] = f"{type(exc).__name__}: {exc}"
        try:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        except Exception as exc:  # noqa: BLE001 - e.g. disk full
            ok = False
            warnings.warn(f"odii.shadow could not write {self.log_path}: {exc}", RuntimeWarning)
        self._bump("processed" if ok else "errors")

    # -- lifecycle ---------------------------------------------------------

    @property
    def stats(self) -> dict[str, int]:
        """Counters: frames, sampled_out, dropped, processed, errors."""
        with self._lock:
            return dict(self._counts)

    def flush(self) -> None:
        """Block until every queued frame has been compared."""
        self._queue.join()

    def close(self) -> None:
        """Drain the queue and stop the worker. Later calls still run the primary."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._queue.put(_STOP)
        self._worker.join()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def shadow(primary, candidate, log_dir: str | Path, **kwargs) -> ShadowPipeline:
    """Wrap ``primary`` so ``candidate`` is compared against it in the background."""
    return ShadowPipeline(primary, candidate, log_dir, **kwargs)


__all__ = ["ShadowPipeline", "shadow"]
