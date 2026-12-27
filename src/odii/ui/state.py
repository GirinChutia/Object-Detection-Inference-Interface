"""In-memory state, allowlisted media/sample registries, and background jobs."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import queue
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..io.stream import _IMAGE_EXTS, _VIDEO_EXTS
from ..models.identify import WEIGHT_EXTS, identify, is_model_path
from ..registry import has as has_model
from ..weights import file_sha256
from .catalog_data import model_nms_mode, model_supports_half, sample_hint

# model files, and the files that can go with them
MODEL_UPLOAD_EXTS = (".onnx", *WEIGHT_EXTS, ".cfg", ".py", ".txt", ".names", ".yaml", ".yml")

_MAX_UPLOADS = 64
_MAX_MODEL_UPLOADS = 16
_MAX_TRACK_JOBS = 32
_MAX_TRACKER_SESSIONS = 32


class APIError(Exception):
    """Structured error mapped to ``{"error": message, "code": code}`` JSON responses."""

    def __init__(self, status: int, message: str, code: str = "BAD_REQUEST") -> None:
        super().__init__(message)
        self.status = status
        self.code = code


@dataclass
class LoadedModelEntry:
    id: str
    label: str
    target: str
    weights: str | None
    device: str
    runtime: str
    is_torch: bool
    class_names: list[str]
    input_size: int | list[int] | None
    nms: str
    default_conf: float
    default_iou: float
    supports_half: bool
    loaded_at: float
    detector: Any = field(repr=False)
    options: dict[str, Any] = field(default_factory=dict)  # what the user gave besides weights
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    source: tuple = field(default=(), repr=False)  # what was loaded, to spot a reload

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "target": self.target,
            "weights": self.weights,
            "device": self.device,
            "runtime": self.runtime,
            "is_torch": self.is_torch,
            "class_names": list(self.class_names),
            "input_size": self.input_size,
            "nms": self.nms,
            "default_conf": self.default_conf,
            "default_iou": self.default_iou,
            "supports_half": self.supports_half,
            "loaded_at": self.loaded_at,
            "options": dict(self.options),
        }


@dataclass
class MediaRecord:
    id: str
    name: str
    kind: str  # "image" | "video"
    path: Path
    group: str
    width: int
    height: int
    size_bytes: int
    fps: float | None = None
    frame_count: int | None = None
    duration_s: float | None = None
    hint: str = ""
    url_prefix: str = "/api/samples"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "width": self.width,
            "height": self.height,
            "size_bytes": self.size_bytes,
            "url": f"{self.url_prefix}/{self.id}",
        }
        if self.url_prefix == "/api/samples":
            out["group"] = self.group
            out["hint"] = self.hint
        if self.kind == "video":
            if self.fps is not None:
                out["fps"] = self.fps
            if self.frame_count is not None:
                out["frame_count"] = self.frame_count
            if self.duration_s is not None:
                out["duration_s"] = self.duration_s
        return out


@dataclass
class TrackJob:
    id: str
    model_id: str
    source_name: str
    events: queue.Queue[tuple[str, dict[str, Any]] | None]
    cancel_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    mp4_path: Path | None = None
    jsonl_path: Path | None = None
    has_mp4: bool = False
    has_jsonl: bool = False
    done: bool = False


@dataclass
class TrackerSession:
    id: str
    tracker: Any
    kind: str
    conf: float
    lost_seconds: float
    lock: threading.Lock = field(default_factory=threading.Lock)


def probe_capabilities() -> dict[str, Any]:
    """Detect optional ODII extras via ``find_spec`` without importing torch."""
    has_torch = importlib.util.find_spec("torch") is not None
    has_torchvision = importlib.util.find_spec("torchvision") is not None
    has_onnxruntime = importlib.util.find_spec("onnxruntime") is not None
    has_onnx = importlib.util.find_spec("onnx") is not None
    has_transformers = importlib.util.find_spec("transformers") is not None
    has_hotcoco = importlib.util.find_spec("hotcoco") is not None

    ort_providers: list[str] = []
    if has_onnxruntime:
        try:
            import onnxruntime as ort

            ort_providers = list(ort.get_available_providers())
        except (ImportError, OSError, RuntimeError):
            ort_providers = []

    return {
        "torch": has_torch and has_torchvision,
        "onnx": has_onnxruntime,
        "export": has_onnx and has_onnxruntime,
        "detr": has_transformers and has_torch,
        "eval": has_hotcoco,
        "ort_providers": ort_providers,
    }


def _identity(value: Any, uploads: Path) -> str:
    """The value as text. A file under ``uploads`` is told by its hash instead, because each
    upload of it lands in a new folder. Nothing outside ``uploads`` is read."""
    if isinstance(value, (str, Path)):
        path = os.path.normpath(value)
        if path.startswith(os.path.normpath(uploads) + os.sep) and os.path.isfile(path):
            return file_sha256(path)
    return str(value)


def _probe_media_file(path: Path, kind: str) -> tuple[int, int, float | None, int | None, float | None]:
    """Return ``(width, height, fps, frame_count, duration_s)`` without loading full video."""
    if kind == "image":
        try:
            from PIL import Image

            with Image.open(path) as im:
                w, h = im.size
            return int(w), int(h), None, None, None
        except (ImportError, OSError, ValueError):
            img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if img is None:
                return 0, 0, None, None, None
            h, w = img.shape[:2]
            return int(w), int(h), None, None, None

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return 0, 0, None, None, None
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps_raw = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = fps_raw if 0.0 < fps_raw <= 1000.0 else None
        fc_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_count = fc_raw if fc_raw > 0 else None
        duration_s = (frame_count / fps) if (frame_count and fps) else None
        return w, h, fps, frame_count, duration_s
    finally:
        cap.release()


def _infer_input_size(detector: Any) -> int | list[int] | None:
    pre = getattr(detector, "pre", None)
    if pre is None:
        return None
    if hasattr(pre, "height") and hasattr(pre, "width"):
        h, w = int(pre.height), int(pre.width)
        return h if h == w else [h, w]
    size = getattr(pre, "size", None)
    if size is None:
        return None
    if isinstance(size, (tuple, list)) and len(size) == 2:
        h, w = int(size[0]), int(size[1])
        return h if h == w else [h, w]
    if isinstance(size, (int, np.integer)):
        return int(size)
    return None


def _infer_runtime(detector: Any) -> tuple[str, bool]:
    model = getattr(detector, "model", None)
    if model is not None:
        is_torch = bool(getattr(model, "is_torch", False))
        if is_torch:
            return f"torch-{getattr(model, 'dtype', 'fp32')}", True
        rt = getattr(model, "runtime_name", None)
        if rt:
            return str(rt), False
    return type(detector).__name__, False


def _infer_nms(target: str, detector: Any) -> str:
    post = getattr(detector, "post", None)
    post_name = type(post).__name__.lower() if post is not None else ""
    if "detr" in post_name or "yolov10" in post_name or "end2end" in post_name:
        return "none"
    model_name = getattr(detector, "model_name", None) or target
    return model_nms_mode(str(model_name))


def _infer_device(detector: Any, requested: str | None) -> str:
    dev = getattr(detector, "device", None)
    if dev is not None:
        return str(dev)
    if requested and requested != "auto":
        return str(requested)
    model = getattr(detector, "model", None)
    session = getattr(model, "session", None)
    if session is not None and hasattr(session, "get_providers"):
        try:
            provs = session.get_providers()
            if provs:
                first = str(provs[0])
                if "CoreML" in first:
                    return "coreml"
                if "CUDA" in first:
                    return "cuda"
                return "cpu"
        except (AttributeError, RuntimeError, TypeError):
            return "cpu"
    return "cpu"


def _stable_sample_id(group: str, rel: str) -> str:
    digest = hashlib.sha1(f"{group}:{rel}".encode()).hexdigest()[:12]
    stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in Path(rel).stem)[:24]
    return f"{stem}_{digest}" if stem else digest


class StudioState:
    """Thread-safe container for loaded models, media registries, and active jobs."""

    def __init__(
        self,
        *,
        samples_dir: str | Path | None = None,
        weights_dir: str | Path | None = None,
        root_dir: str | Path | None = None,
    ) -> None:
        self._root_dir = Path(root_dir).resolve() if root_dir else Path.cwd().resolve()
        self._extra_samples_dir = Path(samples_dir).resolve() if samples_dir else None
        self._extra_weights_dir = Path(weights_dir).resolve() if weights_dir else None
        self._temp_dir = tempfile.TemporaryDirectory(prefix="odii-studio-")
        self.temp_path = Path(self._temp_dir.name)

        self._lock = threading.Lock()
        self._models: dict[str, LoadedModelEntry] = {}
        self._samples: dict[str, MediaRecord] = {}
        self._uploads: dict[str, MediaRecord] = {}
        self._model_uploads: list[Path] = []
        self._track_jobs: dict[str, TrackJob] = {}
        self._tracker_sessions: dict[str, TrackerSession] = {}
        self._capabilities: dict[str, Any] | None = None
        self._samples_scanned = False

    def capabilities(self) -> dict[str, Any]:
        with self._lock:
            if self._capabilities is None:
                self._capabilities = probe_capabilities()
            return dict(self._capabilities)

    def weight_dirs(self) -> list[Path]:
        dirs: list[Path] = []
        if self._extra_weights_dir is not None and self._extra_weights_dir.is_dir():
            dirs.append(self._extra_weights_dir)
        for rel in ("weights", "output"):
            cand = (self._root_dir / rel).resolve()
            if cand.is_dir() and cand not in dirs:
                dirs.append(cand)
        return dirs

    # -- models ---------------------------------------------------------------

    def _shown_path(self, path) -> str | None:
        """A path as the user knows it: an uploaded file goes by its name, not its temporary path."""
        if path is None:
            return None
        return Path(path).name if self.temp_path in Path(path).parents else str(path)

    def new_model_upload(self, filename: str) -> Path:
        """Where to store an uploaded model file. It is deleted when the server stops."""
        name = Path(filename.replace("\\", "/")).name
        if Path(name).suffix.lower() not in MODEL_UPLOAD_EXTS:
            raise APIError(400, f"{name or 'This file'} isn't a model file. Choose a "
                                f"{', '.join(MODEL_UPLOAD_EXTS)} file.", code="BAD_REQUEST")
        folder = self.temp_path / "models" / uuid.uuid4().hex[:12]
        folder.mkdir(parents=True)
        path = folder / name
        evicted_dirs: list[Path] = []
        with self._lock:
            self._model_uploads.append(path)
            while len(self._model_uploads) > _MAX_MODEL_UPLOADS:
                old = self._model_uploads.pop(0)
                evicted_dirs.append(old.parent)
        for evicted_dir in evicted_dirs:
            shutil.rmtree(evicted_dir, ignore_errors=True)
        return path

    def register_model(
        self,
        detector: Any,
        *,
        target: str,
        weights: str | None = None,
        device: str | None = None,
        label: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> LoadedModelEntry:
        options = {k: v for k, v in (options or {}).items() if v}
        if weights is None and not has_model(str(target)) and is_model_path(target):
            # a trained file: keep the model it holds as the target and show the file's name
            label = label or Path(target).name
            if Path(target).suffix.lower() == ".onnx":
                model_name = getattr(detector, "model_name", None)
                target, weights = (str(model_name) if model_name else target), target
            else:
                info = identify(target, config=options.get("config"), exp=options.get("exp"))
                target, weights = info.model or target, target
        runtime, is_torch = _infer_runtime(detector)
        raw_conf = getattr(detector, "conf", 0.5)
        default_conf = (
            float(raw_conf)
            if isinstance(raw_conf, (int, float, np.integer, np.floating))
            and not isinstance(raw_conf, bool)
            else 0.5
        )
        raw_iou = getattr(detector, "iou", 0.45)
        default_iou = (
            float(raw_iou)
            if isinstance(raw_iou, (int, float, np.integer, np.floating))
            and not isinstance(raw_iou, bool)
            else 0.45
        )
        target_str = str(target)
        display_label = label or Path(target_str).name
        uploads = self.temp_path
        source = (_identity(target_str, uploads), _identity(weights, uploads), display_label,
                  str(device),
                  repr(sorted((k, _identity(v, uploads)) for k, v in options.items())))
        names = getattr(detector, "class_names", None)
        # the target of a trained file can be its path, so the stages also say what it is
        post_name = type(getattr(detector, "post", None)).__name__
        supports_half = (post_name != "FasterRCNNPostprocessor"
                         and model_supports_half(target_str, is_torch=is_torch))
        entry = LoadedModelEntry(
            id=uuid.uuid4().hex[:10],
            label=display_label,
            target=target_str,
            weights=self._shown_path(weights),
            device=_infer_device(detector, device),
            runtime=runtime,
            is_torch=is_torch,
            class_names=list(names) if names is not None else [],
            input_size=_infer_input_size(detector),
            nms=_infer_nms(target_str, detector),
            default_conf=default_conf,
            default_iou=default_iou,
            supports_half=supports_half,
            loaded_at=time.time(),
            detector=detector,
            options={k: self._shown_path(v) if isinstance(v, str) else v
                     for k, v in options.items()},
            source=source,
        )
        with self._lock:
            # the same files and settings again: keep the row, with the newly loaded detector
            same = next((m.id for m in self._models.values() if m.source == source), None)
            if same is not None:
                entry.id = same
            self._models[entry.id] = entry
        return entry

    def list_models(self) -> list[dict[str, Any]]:
        with self._lock:
            return [m.to_dict() for m in self._models.values()]

    def model_count(self) -> int:
        with self._lock:
            return len(self._models)

    def get_model(self, model_id: str) -> LoadedModelEntry:
        with self._lock:
            entry = self._models.get(model_id)
        if entry is None:
            raise APIError(404, f"Model {model_id!r} is not loaded", code="NOT_FOUND")
        return entry

    def delete_model(self, model_id: str) -> bool:
        with self._lock:
            removed = self._models.pop(model_id, None)
        if removed is None:
            raise APIError(404, f"Model {model_id!r} is not loaded", code="NOT_FOUND")
        return True

    # -- samples --------------------------------------------------------------

    def _scan_samples_locked(self) -> None:
        self._samples.clear()
        roots: list[tuple[str, Path, bool]] = [
            ("examples", self._root_dir / "examples" / "images", True),
            ("tests", self._root_dir / "tests" / "images", False),
            ("tracking", self._root_dir / "output" / "tracking", False),
        ]
        if self._extra_samples_dir is not None:
            roots.append(("custom", self._extra_samples_dir, True))

        seen_paths: set[Path] = set()
        for base_group, root, recursive in roots:
            if not root.is_dir():
                continue
            iterator = root.rglob("*") if recursive else root.iterdir()
            candidates = sorted(
                (p for p in iterator if p.is_file() and not p.name.startswith(".")),
                key=lambda p: (
                    1 if (p.stem.lower() == "tracked" or p.stem.lower().startswith("tracked_")) else 0,
                    str(p).lower(),
                ),
            )
            for path in candidates:
                ext = path.suffix.lower()
                if ext in _IMAGE_EXTS:
                    kind = "image"
                elif ext in _VIDEO_EXTS:
                    kind = "video"
                else:
                    continue
                resolved = path.resolve()
                if resolved in seen_paths:
                    continue
                seen_paths.add(resolved)
                rel = path.relative_to(root).as_posix()
                group = base_group
                if base_group == "examples" and "/" in rel:
                    group = rel.split("/", 1)[0]
                w, h, fps, frame_count, duration_s = _probe_media_file(resolved, kind)
                sid = _stable_sample_id(base_group, rel)
                self._samples[sid] = MediaRecord(
                    id=sid,
                    name=path.name,
                    kind=kind,
                    path=resolved,
                    group=group,
                    width=w,
                    height=h,
                    size_bytes=resolved.stat().st_size,
                    fps=fps,
                    frame_count=frame_count,
                    duration_s=duration_s,
                    hint=sample_hint(path.name),
                    url_prefix="/api/samples",
                )
        self._samples_scanned = True

    def list_samples(self, *, rescan: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            if rescan or not self._samples_scanned:
                self._scan_samples_locked()
            return [s.to_dict() for s in self._samples.values()]

    def get_sample(self, sample_id: str) -> MediaRecord:
        with self._lock:
            if not self._samples_scanned:
                self._scan_samples_locked()
            rec = self._samples.get(sample_id)
        if rec is None:
            raise APIError(404, f"Sample {sample_id!r} not found", code="NOT_FOUND")
        return rec

    # -- uploads --------------------------------------------------------------

    def register_upload(self, filename: str, data: bytes) -> MediaRecord:
        safe_name = Path(filename or "upload.bin").name
        ext = Path(safe_name).suffix.lower()
        if ext in _IMAGE_EXTS:
            kind = "image"
        elif ext in _VIDEO_EXTS:
            kind = "video"
        else:
            # Sniff image bytes if extension missing/unknown
            buf = np.frombuffer(data, dtype=np.uint8)
            if cv2.imdecode(buf, cv2.IMREAD_UNCHANGED) is not None:
                kind = "image"
                ext = ".png"
            else:
                raise APIError(
                    400,
                    f"Unsupported media file type {safe_name!r}. "
                    "Upload an image or video file.",
                    code="BAD_REQUEST",
                )

        media_id = uuid.uuid4().hex[:12]
        dest = self.temp_path / f"upload_{media_id}{ext}"
        dest.write_bytes(data)
        w, h, fps, frame_count, duration_s = _probe_media_file(dest, kind)
        if kind == "image" and (w <= 0 or h <= 0):
            dest.unlink(missing_ok=True)
            raise APIError(400, "Could not decode uploaded image", code="BAD_REQUEST")
        if kind == "video":
            readable = w > 0 and h > 0
            if readable:
                cap = cv2.VideoCapture(str(dest))
                try:
                    ok, _ = cap.read() if cap.isOpened() else (False, None)
                    readable = bool(ok)
                finally:
                    cap.release()
            if not readable:
                dest.unlink(missing_ok=True)
                raise APIError(400, "Could not decode uploaded video", code="BAD_REQUEST")

        rec = MediaRecord(
            id=media_id,
            name=safe_name,
            kind=kind,
            path=dest,
            group="uploads",
            width=w,
            height=h,
            size_bytes=len(data),
            fps=fps,
            frame_count=frame_count,
            duration_s=duration_s,
            url_prefix="/api/media",
        )
        evicted_paths: list[Path] = []
        with self._lock:
            self._uploads[media_id] = rec
            while len(self._uploads) > _MAX_UPLOADS:
                oldest_id = next(iter(self._uploads))
                evicted_paths.append(self._uploads.pop(oldest_id).path)
        for evicted_path in evicted_paths:
            evicted_path.unlink(missing_ok=True)
        return rec

    def get_upload(self, media_id: str) -> MediaRecord:
        with self._lock:
            rec = self._uploads.get(media_id)
        if rec is None:
            raise APIError(404, f"Uploaded media {media_id!r} not found", code="NOT_FOUND")
        return rec

    def resolve_media(self, source_kind: str, source_id: str) -> MediaRecord:
        if source_kind == "sample":
            return self.get_sample(source_id)
        if source_kind == "upload":
            return self.get_upload(source_id)
        raise APIError(
            400,
            f"Invalid source_kind {source_kind!r}; expected 'sample' or 'upload'",
            code="BAD_REQUEST",
        )

    # -- tracking jobs --------------------------------------------------------

    def register_track_job(self, job: TrackJob) -> None:
        evicted_jobs: list[TrackJob] = []
        with self._lock:
            self._track_jobs[job.id] = job
            while len(self._track_jobs) > _MAX_TRACK_JOBS:
                victim_id = next(
                    (jid for jid, j in self._track_jobs.items() if j.done),
                    next(iter(self._track_jobs)),
                )
                evicted_jobs.append(self._track_jobs.pop(victim_id))
        for evicted in evicted_jobs:
            evicted.cancel_event.set()
            if evicted.mp4_path is not None:
                evicted.mp4_path.unlink(missing_ok=True)
            if evicted.jsonl_path is not None:
                evicted.jsonl_path.unlink(missing_ok=True)

    def get_track_job(self, job_id: str) -> TrackJob:
        with self._lock:
            job = self._track_jobs.get(job_id)
        if job is None:
            raise APIError(404, f"Tracking job {job_id!r} not found", code="NOT_FOUND")
        return job

    def cancel_track_job(self, job_id: str) -> None:
        job = self.get_track_job(job_id)
        job.cancel_event.set()

    # -- webcam tracker sessions ----------------------------------------------

    def get_or_create_tracker_session(
        self,
        session_id: str | None,
        *,
        kind: str,
        conf: float,
        lost_seconds: float,
        reset: bool = False,
    ) -> TrackerSession:
        from ..tracking.tracker import Tracker

        sid = session_id or uuid.uuid4().hex[:12]
        with self._lock:
            existing = self._tracker_sessions.get(sid)
            if (
                existing is not None
                and not reset
                and existing.kind == kind
                and existing.conf == conf
                and existing.lost_seconds == lost_seconds
            ):
                self._tracker_sessions.pop(sid)
                self._tracker_sessions[sid] = existing
                return existing
            low_conf = min(0.1, conf)
            tracker = Tracker(
                kind,
                conf=conf,
                low_conf=low_conf,
                lost_seconds=lost_seconds,
            )
            session = TrackerSession(
                id=sid,
                tracker=tracker,
                kind=kind,
                conf=conf,
                lost_seconds=lost_seconds,
            )
            self._tracker_sessions.pop(sid, None)
            self._tracker_sessions[sid] = session
            while len(self._tracker_sessions) > _MAX_TRACKER_SESSIONS:
                self._tracker_sessions.pop(next(iter(self._tracker_sessions)))
            return session

    # -- lifecycle ------------------------------------------------------------

    def cleanup(self) -> None:
        with self._lock:
            jobs = list(self._track_jobs.values())
            self._track_jobs.clear()
            self._tracker_sessions.clear()
        for job in jobs:
            job.cancel_event.set()
        for job in jobs:
            if job.thread is not None and job.thread.is_alive():
                job.thread.join(timeout=2.0)
        self._temp_dir.cleanup()
