"""Prefetched streaming inference engine with bounded queue and latest-frame drop mode.

numpy-only at import time: importing this module never imports torch.
"""

from __future__ import annotations

import glob
import math
import queue
import threading
import time
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import numpy as np
from loguru import logger

from odii.detections import Detections
from odii.pipeline import _detector_has_windowing, _load_image

_LIVE_PREFIXES = ("rtsp://", "http://", "https://")
_VIDEO_EXTS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".ogv"})
_IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
_GLOB_CHARS = ("*", "?", "[")

_EOF = object()

#: a connection must survive this long (frames or seconds) before it restores the
#: reconnect budget, so a source that drops after one frame can't retry forever
_STABLE_FRAMES = 30
_STABLE_SECONDS = 10.0


@dataclass
class _ErrorItem:
    exc: BaseException


@dataclass
class FrameResult:
    """Result yielded for each processed frame from :func:`stream`.

    ``timestamp`` is in seconds and strictly increasing within a stream. For video files and
    finite HTTP videos it is the time within the video; for live sources (camera index, RTSP,
    live HTTP) it is ``time.monotonic()`` when the reader thread received the frame. It is
    ``None`` for images, folders, globs and sequences.
    """

    index: int
    source: str
    image: np.ndarray
    detections: Detections
    latency_ms: float
    quality: dict[str, Any] | None = None
    triage_state: str | None = None
    timestamp: float | None = None


#: one decoded frame as read from a source: (source label, image, timestamp)
_Frame = tuple[str, np.ndarray, float | None]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_params(
    *,
    batch_size: int,
    prefetch: int,
    max_reconnects: int,
    reconnect_delay: float,
    max_frames: int | None,
) -> None:
    if not _is_int(batch_size) or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")
    if not _is_int(prefetch) or prefetch < 1:
        raise ValueError(f"prefetch must be an integer >= 1, got {prefetch!r}")
    if not _is_int(max_reconnects) or max_reconnects < 0:
        raise ValueError(f"max_reconnects must be an integer >= 0, got {max_reconnects!r}")
    if (
        isinstance(reconnect_delay, bool)
        or not isinstance(reconnect_delay, (int, float, np.integer, np.floating))
        or not math.isfinite(float(reconnect_delay))
        or float(reconnect_delay) < 0.0
    ):
        raise ValueError(
            f"reconnect_delay must be a finite number >= 0, got {reconnect_delay!r}"
        )
    if max_frames is not None and (not _is_int(max_frames) or max_frames < 0):
        raise ValueError(
            f"max_frames must be an integer >= 0 or None, got {max_frames!r}"
        )


def _classify_source(source: Any) -> str:
    if _is_int(source):
        return "live"
    if isinstance(source, str):
        if source.lower().startswith(_LIVE_PREFIXES):
            return "live"
        if Path(source).exists():
            return "path"
        if any(ch in source for ch in _GLOB_CHARS):
            return "glob"
        return "path"
    if isinstance(source, Path):
        return "path"
    if isinstance(source, Sequence) and not isinstance(source, (bytes, bytearray)):
        return "sequence"
    raise TypeError(f"Unsupported stream source type: {type(source).__name__}")


def _is_finite_http(source: Any, cap: Any) -> bool:
    """True for an HTTP(S) URL that is a finite file rather than a live stream."""
    if not isinstance(source, str) or not source.lower().startswith(("http://", "https://")):
        return False
    if Path(urlparse(source).path).suffix.lower() in _VIDEO_EXTS | _IMAGE_EXTS:
        return True
    if not cap.isOpened():
        return False
    import cv2

    count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    return math.isfinite(count) and count > 0


def _video_timestamp(cap: Any, previous: float | None) -> float:
    """Time of the frame just read, falling back to ``previous + 1/fps``.

    Backends report position unreliably, so a value that is missing or does not move
    forward is replaced.
    """
    import cv2

    pos = cap.get(cv2.CAP_PROP_POS_MSEC)
    seconds = pos / 1000.0 if pos is not None else math.nan
    # 0.1 ms margin: a value equal to the previous one up to rounding has not moved
    floor = -math.inf if previous is None else previous + 1e-4
    if math.isfinite(seconds) and seconds >= 0.0 and seconds > floor:
        return seconds
    if previous is None:
        return 0.0
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    return previous + 1.0 / fps


def _redact_source(source: Any) -> str:
    """Return a display label for ``source`` with URL userinfo redacted."""
    text = str(source)
    if not text.lower().startswith(_LIVE_PREFIXES):
        return text
    try:
        parsed = urlparse(text)
    except ValueError:
        return text
    if parsed.username is None and parsed.password is None and "@" not in parsed.netloc:
        return text
    _, sep, hostport = parsed.netloc.rpartition("@")
    if not sep:
        return text
    return urlunparse(parsed._replace(netloc=f"***@{hostport}"))


def _warn_no_frames(label: str, attempts: int) -> None:
    hint = ""
    if label.lower().startswith(("http://", "https://")):
        hint = (" If it is a video file, the server may not support range requests "
                "(`python -m http.server` doesn't), which some MP4 files need.")
    logger.warning(
        "Source {} failed to yield any frames after {} reconnect attempt(s).{}",
        label, attempts, hint,
    )


def _iter_video_capture(
    source: Any,
    *,
    is_live: bool,
    reconnect: bool,
    max_reconnects: int,
    reconnect_delay: float,
    stop_event: threading.Event,
) -> Iterator[_Frame]:
    import cv2

    src_label = _redact_source(source)
    cap = cv2.VideoCapture(source)
    attempt = 0
    finite = False
    yielded = False
    frames_on_connection = 0
    connected_at = 0.0
    timestamp: float | None = None
    video_time = False
    try:
        if not is_live and not cap.isOpened():
            raise ValueError(f"Could not open video source: {source!r}")

        while not stop_event.is_set():
            finite = finite or (is_live and _is_finite_http(source, cap))
            if not cap.isOpened():
                if not is_live or not reconnect or attempt >= max_reconnects:
                    if is_live and reconnect and not yielded and attempt >= max_reconnects:
                        _warn_no_frames(src_label, attempt)
                    break
                delay = min(reconnect_delay * (2 ** min(attempt, 30)), 60.0)
                attempt += 1
                if stop_event.wait(delay):
                    break
                cap.release()
                cap = cv2.VideoCapture(source)
                frames_on_connection = 0
                continue

            ok, frame = cap.read()
            read_at = time.monotonic()
            if not ok or frame is None:
                if finite and yielded:
                    break  # end of file; reconnecting would replay it
                if not is_live or not reconnect or attempt >= max_reconnects:
                    if is_live and reconnect and not yielded and attempt >= max_reconnects:
                        _warn_no_frames(src_label, attempt)
                    break
                delay = min(reconnect_delay * (2 ** min(attempt, 30)), 60.0)
                attempt += 1
                if stop_event.wait(delay):
                    break
                cap.release()
                cap = cv2.VideoCapture(source)
                frames_on_connection = 0
                continue

            if frames_on_connection == 0:
                connected_at = time.monotonic()
            frames_on_connection += 1
            if (
                frames_on_connection >= _STABLE_FRAMES
                or time.monotonic() - connected_at >= _STABLE_SECONDS
            ):
                attempt = 0
            if not yielded:
                video_time = finite or not is_live  # fixed, so the clock never switches
            if video_time:
                timestamp = _video_timestamp(cap, timestamp)
            elif timestamp is None or read_at > timestamp:
                timestamp = read_at
            else:
                timestamp += 1e-6  # coarse clocks can repeat a value
            yielded = True
            yield src_label, frame, timestamp
    finally:
        cap.release()


def _iter_source(
    source: Any,
    kind: str,
    *,
    has_windowing: bool,
    reconnect: bool,
    max_reconnects: int,
    reconnect_delay: float,
    stop_event: threading.Event,
) -> Iterator[_Frame]:
    if kind == "live":
        yield from _iter_video_capture(
            source,
            is_live=True,
            reconnect=reconnect,
            max_reconnects=max_reconnects,
            reconnect_delay=reconnect_delay,
            stop_event=stop_event,
        )
        return

    if kind == "glob":
        paths = sorted(p for p in glob.glob(source) if Path(p).is_file())
        if not paths:
            logger.warning("No files match {!r}", source)
        for p in paths:
            if stop_event.is_set():
                return
            yield p, _load_image(p, has_windowing=has_windowing), None
        return

    if kind == "path":
        p = Path(source)
        if p.is_dir():
            img_paths = sorted(
                child
                for child in p.iterdir()
                if child.is_file() and child.suffix.lower() in _IMAGE_EXTS
            )
            if not img_paths:
                logger.warning("No images found in folder {!r}", source)
            for child in img_paths:
                if stop_event.is_set():
                    return
                yield str(child), _load_image(child, has_windowing=has_windowing), None
            return
        if p.is_file():
            if p.suffix.lower() in _VIDEO_EXTS:
                yield from _iter_video_capture(
                    str(p),
                    is_live=False,
                    reconnect=False,
                    max_reconnects=0,
                    reconnect_delay=0.0,
                    stop_event=stop_event,
                )
            else:
                yield str(p), _load_image(p, has_windowing=has_windowing), None
            return
        raise FileNotFoundError(f"Stream source not found: {source!r}")

    # kind == "sequence"
    for idx, item in enumerate(source):
        if stop_event.is_set():
            return
        if isinstance(item, np.ndarray):
            yield f"frame_{idx}", _load_image(item, has_windowing=has_windowing), None
        else:
            yield str(item), _load_image(item, has_windowing=has_windowing), None


def _quality_from_det(det: Detections) -> dict[str, Any] | None:
    if not det.meta:
        return None
    q = det.meta.get("quality")
    return q if isinstance(q, dict) else None


def _run_triage(
    triage_gate: Any,
    detector: Any,
    idx: int,
    src: str,
    img: np.ndarray,
    iou: float | None,
    run_id: str,
    timestamp: float | None,
) -> FrameResult:
    t0 = time.perf_counter()
    res = triage_gate.evaluate(detector, img, iou=iou, frame_id=f"{run_id}_frame_{idx:06d}")
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return FrameResult(
        index=idx,
        source=src,
        image=img,
        detections=res.detections,
        latency_ms=latency_ms,
        quality=_quality_from_det(res.detections),
        triage_state=res.state,
        timestamp=timestamp,
    )


def _run_single(
    detector: Any,
    idx: int,
    src: str,
    img: np.ndarray,
    call_kwargs: dict[str, Any],
    timestamp: float | None,
) -> FrameResult:
    t0 = time.perf_counter()
    det = detector(img, **call_kwargs)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return FrameResult(
        index=idx,
        source=src,
        image=img,
        detections=det,
        latency_ms=latency_ms,
        quality=_quality_from_det(det),
        triage_state=None,
        timestamp=timestamp,
    )


def _run_batch(
    detector: Any,
    batch: list[tuple[int, str, np.ndarray, float | None]],
    batch_size: int,
    call_kwargs: dict[str, Any],
) -> list[FrameResult]:
    imgs = [item[2] for item in batch]
    t0 = time.perf_counter()
    dets = detector(imgs, batch_size=batch_size, **call_kwargs)
    per_frame_ms = ((time.perf_counter() - t0) * 1000.0) / len(batch)
    return [
        FrameResult(
            index=idx,
            source=src,
            image=img,
            detections=det,
            latency_ms=per_frame_ms,
            quality=_quality_from_det(det),
            triage_state=None,
            timestamp=ts,
        )
        for (idx, src, img, ts), det in zip(batch, dets)
    ]


def _stream_drop_frames(
    detector: Any,
    source: Any,
    kind: str,
    *,
    has_windowing: bool,
    call_kwargs: dict[str, Any],
    iou: float | None,
    reconnect: bool,
    max_reconnects: int,
    reconnect_delay: float,
    max_frames: int | None,
    triage_gate: Any,
) -> Iterator[FrameResult]:
    stop_event = threading.Event()
    cond = threading.Condition()
    latest_item: tuple[int, str, np.ndarray, float | None] | None = None
    has_item = False
    done = False
    error: BaseException | None = None

    def _producer() -> None:
        nonlocal latest_item, has_item, done, error
        try:
            for idx, (src, img, ts) in enumerate(
                _iter_source(
                    source,
                    kind,
                    has_windowing=has_windowing,
                    reconnect=reconnect,
                    max_reconnects=max_reconnects,
                    reconnect_delay=reconnect_delay,
                    stop_event=stop_event,
                )
            ):
                if stop_event.is_set():
                    break
                with cond:
                    latest_item = (idx, src, img, ts)
                    has_item = True
                    cond.notify_all()
                if max_frames is not None and idx + 1 >= max_frames:
                    break
        except Exception as exc:  # noqa: BLE001 - forwarded to consumer thread
            with cond:
                if not stop_event.is_set():
                    error = exc
        finally:
            with cond:
                done = True
                cond.notify_all()

    run_id = uuid.uuid4().hex[:12]  # keeps review files of different streams apart
    thread = threading.Thread(target=_producer, name="odii-stream-reader", daemon=True)
    thread.start()
    try:
        while True:
            with cond:
                while not has_item and not done and error is None and not stop_event.is_set():
                    cond.wait(timeout=0.1)
                if has_item:
                    assert latest_item is not None
                    idx, src, img, ts = latest_item
                    latest_item = None
                    has_item = False
                elif error is not None:
                    raise error
                elif done or stop_event.is_set():
                    break
                else:
                    continue

            if triage_gate is not None:
                yield _run_triage(triage_gate, detector, idx, src, img, iou, run_id, ts)
            else:
                yield _run_single(detector, idx, src, img, call_kwargs, ts)
    finally:
        stop_event.set()
        with cond:
            cond.notify_all()
        thread.join(timeout=2.0)


def _stream_queued(
    detector: Any,
    source: Any,
    kind: str,
    *,
    has_windowing: bool,
    call_kwargs: dict[str, Any],
    iou: float | None,
    batch_size: int,
    prefetch: int,
    reconnect: bool,
    max_reconnects: int,
    reconnect_delay: float,
    max_frames: int | None,
    triage_gate: Any,
) -> Iterator[FrameResult]:
    stop_event = threading.Event()
    q: queue.Queue[Any] = queue.Queue(maxsize=prefetch)

    def _put(item: Any) -> bool:
        while not stop_event.is_set():
            try:
                q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _producer() -> None:
        try:
            for idx, (src, img, ts) in enumerate(
                _iter_source(
                    source,
                    kind,
                    has_windowing=has_windowing,
                    reconnect=reconnect,
                    max_reconnects=max_reconnects,
                    reconnect_delay=reconnect_delay,
                    stop_event=stop_event,
                )
            ):
                if stop_event.is_set():
                    return
                if not _put((idx, src, img, ts)):
                    return
                if max_frames is not None and idx + 1 >= max_frames:
                    break
        except Exception as exc:  # noqa: BLE001 - forwarded to consumer thread
            if not stop_event.is_set():
                _put(_ErrorItem(exc))
        finally:
            if not stop_event.is_set():
                _put(_EOF)

    run_id = uuid.uuid4().hex[:12]  # keeps review files of different streams apart
    thread = threading.Thread(target=_producer, name="odii-stream-reader", daemon=True)
    thread.start()
    use_batch = triage_gate is None and batch_size > 1
    batch: list[tuple[int, str, np.ndarray, float | None]] = []
    try:
        while True:
            try:
                item = q.get(timeout=0.1)
            except queue.Empty:
                if not thread.is_alive() and q.empty():
                    break
                continue

            if item is _EOF:
                if batch:
                    yield from _run_batch(detector, batch, batch_size, call_kwargs)
                    batch.clear()
                break

            if isinstance(item, _ErrorItem):
                if batch:
                    yield from _run_batch(detector, batch, batch_size, call_kwargs)
                    batch.clear()
                raise item.exc

            idx, src, img, ts = item
            if triage_gate is not None:
                yield _run_triage(triage_gate, detector, idx, src, img, iou, run_id, ts)
            elif use_batch:
                batch.append((idx, src, img, ts))
                if len(batch) >= batch_size:
                    yield from _run_batch(detector, batch, batch_size, call_kwargs)
                    batch.clear()
            else:
                yield _run_single(detector, idx, src, img, call_kwargs, ts)
    finally:
        stop_event.set()
        thread.join(timeout=2.0)


def stream(
    detector: Any,
    source: Any,
    *,
    conf: float | dict | None = None,
    iou: float | None = None,
    batch_size: int = 1,
    prefetch: int = 4,
    drop_frames: bool = False,
    reconnect: bool = True,
    max_reconnects: int = 5,
    reconnect_delay: float = 0.5,
    max_frames: int | None = None,
    triage_gate: Any = None,
) -> Iterator[FrameResult]:
    """Stream frames from ``source`` through ``detector`` with background prefetch.

    Supports webcam indices (``int``), RTSP/HTTP URLs, video files, image directories,
    glob patterns, single image paths, and sequences of paths or BGR ``np.ndarray`` frames.
    """
    _validate_params(
        batch_size=batch_size,
        prefetch=prefetch,
        max_reconnects=max_reconnects,
        reconnect_delay=reconnect_delay,
        max_frames=max_frames,
    )
    kind = _classify_source(source)
    delay_f = float(reconnect_delay)

    if max_frames == 0:
        return iter(())

    call_kwargs: dict[str, Any] = {}
    if conf is not None:
        call_kwargs["conf"] = conf
    if iou is not None:
        call_kwargs["iou"] = iou

    has_windowing = _detector_has_windowing(detector)

    if drop_frames:
        return _stream_drop_frames(
            detector,
            source,
            kind,
            has_windowing=has_windowing,
            call_kwargs=call_kwargs,
            iou=iou,
            reconnect=bool(reconnect),
            max_reconnects=max_reconnects,
            reconnect_delay=delay_f,
            max_frames=max_frames,
            triage_gate=triage_gate,
        )

    return _stream_queued(
        detector,
        source,
        kind,
        has_windowing=has_windowing,
        call_kwargs=call_kwargs,
        iou=iou,
        batch_size=batch_size,
        prefetch=prefetch,
        reconnect=bool(reconnect),
        max_reconnects=max_reconnects,
        reconnect_delay=delay_f,
        max_frames=max_frames,
        triage_gate=triage_gate,
    )


__all__ = ["FrameResult", "stream"]
