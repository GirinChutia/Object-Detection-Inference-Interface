"""Zero-dependency lightweight HTTP inference worker built on stdlib http.server."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
import re
import threading
import time
import uuid
import warnings
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from email import policy as email_policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import metadata
from pathlib import Path
from types import TracebackType
from typing import Any, TextIO
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from ..detections import Detections
from ..enhancers._chain import leaves
from ..pipeline import _detector_has_windowing, _wraps_pipeline
from ..pipeline import _display_image as _pipeline_display_image
from ..post.filters import ClassFilter
from ..pre.hooks import Windowing

_LOG = logging.getLogger(__name__)

MAX_BODY_BYTES = 50 * 1024 * 1024  # 50 MB
MAX_IMAGE_PIXELS = 40_000_000  # 40 MP
MAX_ACTIVE_CONNECTIONS = 64
DEFAULT_READ_TIMEOUT = 30.0  # seconds
#: how long shutdown waits for requests in progress; `docker stop` allows 10 seconds
SHUTDOWN_GRACE = 8.0
_TRUTHY_VALUES = frozenset({"1", "true", "yes"})
_REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._:-]{1,128}")
_TRACE_HEADERS = {
    "request_id": "X-ODII-Request-ID",
    "odii_version": "X-ODII-Version",
    "build": "X-ODII-Build",
    "model_name": "X-ODII-Model-Name",
    "model_sha256": "X-ODII-Model-SHA256",
    "manifest_sha256": "X-ODII-Manifest-SHA256",
}


def _odii_version() -> str | None:
    try:
        return metadata.version("pyodii")
    except metadata.PackageNotFoundError:
        return None


def _trace_headers(trace: dict[str, Any]) -> dict[str, str]:
    """The trace as response headers; a model name may hold text a header can't."""
    out = {}
    for key, header in _TRACE_HEADERS.items():
        if trace.get(key) is not None:
            text = str(trace[key]).encode("ascii", "replace").decode("ascii")
            out[header] = " ".join(text.split())
    return out


def _parse_multipart_image(content_type: str, body: bytes) -> bytes | None:
    """Extract the first uploaded file bytes from a multipart/form-data body."""
    try:
        header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    except UnicodeEncodeError as exc:
        raise _ClientError(400, "Invalid Content-Type header encoding") from exc
    message = BytesParser(policy=email_policy.default).parsebytes(header + body)
    if not message.is_multipart():
        return None

    fallback: bytes | None = None
    for part in message.walk():
        if part.is_multipart():
            continue
        payload = part.get_payload(decode=True)
        if not payload:
            continue
        if part.get_filename():
            return bytes(payload)
        if fallback is None:
            fallback = bytes(payload)
    return fallback


def _parse_float_param(query: dict[str, list[str]], name: str) -> float | None:
    values = query.get(name)
    if not values:
        return None
    raw = values[0]
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid {name} parameter: {raw!r}") from exc
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be a finite number in [0, 1], got {raw!r}")
    return value


def _parse_bool_param(query: dict[str, list[str]], name: str) -> bool:
    values = query.get(name)
    if not values:
        return False
    return values[0].strip().lower() in _TRUTHY_VALUES


class _ClientError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _concurrency_safe(detector: Any) -> bool:
    """True only if every model reachable from ``detector`` is non-torch (e.g. ONNX).

    Torch heads cache grids non-atomically, so anything else (including detectors we
    can't see into) is called one request at a time.
    """
    pipes, opaque = leaves(detector)
    return bool(pipes) and not opaque and not any(p.model.is_torch for p in pipes)


def _find_windowing(detector: Any, _seen: set[int] | None = None) -> Windowing | None:
    """Locate the first ``Windowing`` pre-hook inside ``detector`` or nested wrappers."""
    if detector is None:
        return None
    if _seen is None:
        _seen = set()
    obj_id = id(detector)
    if obj_id in _seen:
        return None
    _seen.add(obj_id)
    pre_hooks = getattr(detector, "pre_hooks", None)
    if isinstance(pre_hooks, Windowing):
        return pre_hooks
    hooks = getattr(pre_hooks, "hooks", None)
    if isinstance(hooks, (list, tuple)):
        found = next((h for h in hooks if isinstance(h, Windowing)), None)
        if found is not None:
            return found
    for attr in ("detector", "primary"):
        inner = getattr(detector, attr, None)
        if inner is not None:
            found = _find_windowing(inner, _seen)
            if found is not None:
                return found
    inners = getattr(detector, "detectors", None)
    if isinstance(inners, (list, tuple)):
        for inner in inners:
            found = _find_windowing(inner, _seen)
            if found is not None:
                return found
    return None


def _display_image(detector: Any, image: np.ndarray) -> np.ndarray:
    """8-bit BGR version of a loaded image, unwrapping enhancer wrappers for ``Windowing``."""
    if image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3:
        return image
    window = _find_windowing(detector)
    if window is not None:
        return window(image)
    return _pipeline_display_image(detector, image)


def _check_image_pixels(data: bytes, max_pixels: int = MAX_IMAGE_PIXELS) -> None:
    """Reject oversized images via PIL header inspection before decoding pixels."""
    try:
        from PIL import Image
    except ImportError:
        return
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as im:
                width, height = im.size
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise _ClientError(
            400, f"Image exceeds maximum allowed size of {max_pixels} pixels"
        ) from None
    except Exception:  # noqa: BLE001 - let cv2.imdecode report corrupt inputs or other formats
        return
    if width * height > max_pixels:
        raise _ClientError(
            400,
            f"Image dimensions {width}x{height} ({width * height} pixels) exceed "
            f"maximum allowed {max_pixels} pixels",
        )


def _check_complete(data: bytes) -> None:
    """Refuse a truncated image, which OpenCV decodes by filling in what is missing.

    A file read while a camera is still writing it would otherwise be answered as if the
    missing part held nothing.
    """
    try:
        from PIL import Image
    except ImportError:
        return
    jpeg = data.startswith(b"\xff\xd8")
    try:
        with Image.open(io.BytesIO(data)) as im:
            if jpeg:
                # a scaled decode still reads the whole file, much faster
                im.draft(im.mode, (max(1, im.width // 8), max(1, im.height // 8)))
            im.load()
    except Exception as exc:  # noqa: BLE001
        # for other formats OpenCV reads more than PIL does, so only truncation counts
        if jpeg or "truncated" in str(exc).lower():
            raise _ClientError(400, "The image is truncated or damaged") from None


def _detectable_classes(detector: Any, names: list[str]) -> list[str]:
    """The classes that can be returned: those a model has and its class filters let through.

    Behind enhancers, a class counts when any of the models can return it.
    """
    pipes, opaque = leaves(detector)
    parts = pipes if pipes and not opaque else [detector]
    found: set[str] = set()
    for part in parts:
        found.update(_filtered_classes(part, names))
    return [name for name in names if name in found]


def _filtered_classes(detector: Any, names: list[str]) -> list[str]:
    own = getattr(detector, "class_names", None)
    names = list(own) if own is not None else names
    # names past the model's last class are never returned
    count = getattr(getattr(detector, "model", None), "num_classes", None)
    if count is not None:
        names = names[:count]
    filters = [f for f in getattr(detector, "post_filters", None) or ()
               if isinstance(f, ClassFilter)]
    include = getattr(detector, "classes", None)
    exclude = getattr(detector, "exclude_classes", None)
    if include is not None or exclude is not None:
        filters.append(ClassFilter(include, exclude))
    one_of_each = Detections(
        np.zeros((len(names), 4), dtype=np.float32),
        np.ones(len(names), dtype=np.float32),
        np.arange(len(names), dtype=np.int64),
        names,
    )
    for keep in filters:
        one_of_each = keep(one_of_each)
    return one_of_each.labels()


def _decode_image(detector: Any, data: bytes) -> np.ndarray:
    """Decode as ``Pipeline.__call__`` loads a file: keep depth only for ``Windowing``."""
    _check_image_pixels(data)
    _check_complete(data)
    buf = np.frombuffer(data, dtype=np.uint8)
    flags = cv2.IMREAD_COLOR
    if _detector_has_windowing(detector):
        flags = cv2.IMREAD_UNCHANGED
    elif _wraps_pipeline(detector) and not data.startswith(b"\xff\xd8"):  # JPEG is 8-bit
        peek = cv2.imdecode(buf, cv2.IMREAD_ANYDEPTH)
        if peek is not None and peek.dtype != np.uint8:
            raise _ClientError(
                400,
                f"Image with dtype {peek.dtype} requires Windowing() in pre_hooks; "
                "send an 8-bit image",
            )
    img = cv2.imdecode(buf, flags)
    if img is None:
        raise _ClientError(400, "Could not decode image")
    return img


class _ThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        *args: Any,
        max_connections: int = MAX_ACTIVE_CONNECTIONS,
        **kwargs: Any,
    ) -> None:
        if max_connections < 1:
            raise ValueError(f"max_connections must be >= 1, got {max_connections}")
        self._conn_slots = threading.BoundedSemaphore(max_connections)
        super().__init__(*args, **kwargs)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._conn_slots.acquire(blocking=False):
            try:
                request.sendall(
                    b"HTTP/1.1 503 Service Unavailable\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Content-Length: 23\r\n"
                    b"Connection: close\r\n\r\n"
                    b'{"error":"Server busy"}'
                )
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._conn_slots.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._conn_slots.release()


def _build_handler(server_wrapper: InferenceServer) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        #: socket timeout for the request line, headers and response writes
        timeout = server_wrapper.read_timeout

        def log_message(self, format: str, *args: Any) -> None:
            # Suppress noisy stderr access logs by default.
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self._send_bytes(status, "application/json", body)

        def _send_bytes(
            self,
            status: int,
            content_type: str,
            body: bytes,
            headers: dict[str, str] | None = None,
        ) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                for name, value in (headers or {}).items():
                    self.send_header(name, value)
                self.end_headers()
                if getattr(self, "command", None) != "HEAD":
                    self.wfile.write(body)
            except ConnectionError:
                self.close_connection = True

        def _not_allowed(self) -> None:
            """405 for a known path asked with the wrong method, else 404."""
            path = urlparse(self.path).path
            allow = {"/predict": "POST", "/health": "GET", "/info": "GET"}.get(path)
            self.close_connection = True  # any request body is left unread
            if allow is None:
                self._send_json(404, {"error": "Not found"})
                return
            body = json.dumps({"error": f"Use {allow} for {path}"}).encode("utf-8")
            self._send_bytes(405, "application/json", body, {"Allow": allow})

        do_PUT = do_PATCH = do_DELETE = do_OPTIONS = _not_allowed

        def do_HEAD(self) -> None:
            self.do_GET()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/predict":
                self._not_allowed()
                return
            if parsed.path == "/health":
                if server_wrapper.ready:
                    self._send_json(200, {"status": "ok", "ready": True})
                else:
                    self._send_json(503, {"status": "starting", "ready": False})
                return
            if parsed.path == "/info":
                self._send_json(200, server_wrapper._build_info())
                return
            self._send_json(404, {"error": "Not found"})

        def _content_length(self) -> int:
            length_header = self.headers.get("Content-Length")
            if length_header is None:
                raise _ClientError(400, "Missing Content-Length header")
            try:
                content_length = int(length_header)
            except ValueError:
                raise _ClientError(400, "Invalid Content-Length header") from None
            if content_length <= 0:
                raise _ClientError(400, "Empty request body")
            if content_length > MAX_BODY_BYTES:
                raise _ClientError(413, "Request body too large")
            return content_length

        def _read_body(self, length: int) -> bytes:
            """Read ``length`` bytes within ``read_timeout`` overall, not just per recv."""
            deadline = time.monotonic() + server_wrapper.read_timeout
            chunks: list[bytes] = []
            remaining = length
            try:
                while remaining > 0:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise TimeoutError
                    self.connection.settimeout(left)
                    chunk = self.rfile.read1(min(remaining, 1 << 16))
                    if not chunk:
                        break
                    chunks.append(chunk)
                    remaining -= len(chunk)
            except TimeoutError:
                raise _ClientError(408, "Timed out reading the request body") from None
            finally:
                self.connection.settimeout(server_wrapper.read_timeout)
            if remaining > 0:
                raise _ClientError(400, "Truncated request body")
            return b"".join(chunks)

        def _read_request(self, parsed, length: int, record: dict[str, Any]):
            """``(image, call_kwargs, annotate)``; holds a read slot, not an inference one."""
            raw_body = self._read_body(length)
            if not raw_body:
                raise _ClientError(400, "Empty request body")

            query = parse_qs(parsed.query)
            try:
                conf = _parse_float_param(query, "conf")
                iou = _parse_float_param(query, "iou")
            except ValueError as exc:
                raise _ClientError(400, str(exc)) from None
            annotate = _parse_bool_param(query, "annotate")

            content_type = self.headers.get("Content-Type", "")
            if content_type.lower().startswith("multipart/form-data"):
                image_bytes = _parse_multipart_image(content_type, raw_body)
                if not image_bytes:
                    raise _ClientError(400, "No image file found in multipart body")
            else:
                image_bytes = raw_body
            if server_wrapper.log_path is not None:
                record["image_sha256"] = hashlib.sha256(image_bytes).hexdigest()

            img = _decode_image(server_wrapper.detector, image_bytes)

            call_kwargs: dict[str, Any] = {}
            if conf is not None:
                call_kwargs["conf"] = conf
            if iou is not None:
                call_kwargs["iou"] = iou
            # the thresholds in effect, for the log
            for name, value in (("conf", conf), ("iou", iou)):
                record[name] = getattr(server_wrapper.detector, name, None) if value is None else value
            return img, call_kwargs, annotate

        def _predict(self, parsed, trace, record) -> tuple[str, bytes]:
            if server_wrapper._stop_event.is_set():
                raise _ClientError(503, "Server is stopping")
            length = self._content_length()
            slots = server_wrapper._read_slots
            if not slots.acquire(timeout=server_wrapper.read_timeout):
                raise _ClientError(503, "Server busy")
            try:
                img, call_kwargs, annotate = self._read_request(parsed, length, record)
                # keep the read slot until inference starts: bounds decoded images in memory
                server_wrapper._semaphore.acquire()
            finally:
                slots.release()
            try:
                detector = server_wrapper.detector
                lock = (
                    nullcontext()
                    if _concurrency_safe(detector)
                    else server_wrapper._call_lock
                )
                with lock:
                    dets = detector(img, **call_kwargs)
            finally:
                server_wrapper._semaphore.release()

            result = dets.to_dict()
            record["detections"] = result
            if annotate:
                annotated = dets.plot(_display_image(server_wrapper.detector, img))
                ok, encoded = cv2.imencode(".jpg", annotated)
                if not ok:
                    raise _ClientError(500, "Could not encode annotated image")
                return "image/jpeg", encoded.tobytes()
            return "application/json", json.dumps({**result, "trace": trace}).encode("utf-8")

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/predict":
                self._not_allowed()
                return

            with server_wrapper._in_progress():
                started = time.monotonic()
                trace = server_wrapper._trace(self.headers.get("X-Request-ID"))
                record: dict[str, Any] = dict.fromkeys(("conf", "iou", "image_sha256", "detections"))
                status: int | None = 200
                error: str | None = None
                content_type, body = "application/json", b""
                try:
                    content_type, body = self._predict(parsed, trace, record)
                except _ClientError as exc:
                    status, error = exc.status, str(exc)
                except ConnectionError:
                    status, error = None, "Client disconnected"
                except Exception:  # noqa: BLE001 - details go to the log, not the client
                    _LOG.exception("Inference request %s failed", trace["request_id"])
                    status, error = 500, "Inference failed; see the server log"

                server_wrapper._write_log(
                    trace,
                    {**record, "status": status, "error": error,
                     "latency_ms": round((time.monotonic() - started) * 1000.0, 1)},
                )
                if status is None:
                    self.close_connection = True
                    return
                if error is not None:
                    content_type = "application/json"
                    body = json.dumps({"error": error}).encode("utf-8")
                self._send_bytes(status, content_type, body, _trace_headers(trace))

    return _Handler


class InferenceServer:
    """Lightweight threaded HTTP server wrapping any ODII ``Detector``.

    Each ``/predict`` answer carries a ``trace``: a request ID (the client's ``X-Request-ID``
    when it is 1 to 128 letters, digits, ``. _ : -``, else a new one), the ODII version, the
    ``ODII_BUILD`` environment variable, and ``model_name`` and ``model_sha256`` from ``info``.
    With ``log_path``, every ``/predict`` request is also appended to that file as one JSON
    line. It holds a hash of the image, never its pixels. The file isn't rotated.
    """

    def __init__(
        self,
        detector: Any,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        max_concurrency: int = 4,
        warmup: bool = True,
        info: dict[str, Any] | None = None,
        read_timeout: float = DEFAULT_READ_TIMEOUT,
        max_pending_reads: int | None = None,
        log_path: str | Path | None = None,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency}")
        if max_pending_reads is None:
            max_pending_reads = max(16, 4 * max_concurrency)
        if (
            isinstance(read_timeout, bool)
            or not isinstance(read_timeout, (int, float))
            or not (math.isfinite(read_timeout) and read_timeout > 0)
        ):
            raise ValueError(f"read_timeout must be a finite number > 0, got {read_timeout!r}")
        if max_pending_reads < 1:
            raise ValueError(f"max_pending_reads must be >= 1, got {max_pending_reads}")
        self.read_timeout = float(read_timeout)
        self.max_pending_reads = max_pending_reads
        self.detector = detector
        self.host = host
        self.port = port
        self.max_concurrency = max_concurrency
        self.warmup = warmup
        self.info = dict(info) if info is not None else {}
        self.ready: bool = False
        self.log_path = None if log_path is None else Path(log_path)
        self._log_file: TextIO | None = None
        self._log_lock = threading.Lock()
        self._active = 0
        self._idle = threading.Condition()
        self._identity = {
            "odii_version": _odii_version(),
            "build": os.environ.get("ODII_BUILD") or None,
            "model_name": self.info.get("model_name") or getattr(detector, "model_name", None),
            "model_sha256": self.info.get("model_sha256"),
            "manifest_sha256": self.info.get("manifest_sha256"),
        }

        self._semaphore = threading.Semaphore(max_concurrency)
        self._read_slots = threading.BoundedSemaphore(max_pending_reads)
        self._call_lock = threading.Lock()
        self._httpd: _ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    @property
    def server_address(self) -> tuple[str, int]:
        if self._httpd is not None:
            host, port = self._httpd.server_address[:2]
            return (str(host), int(port))
        return (self.host, self.port)

    @property
    def url(self) -> str:
        host, port = self.server_address
        return f"http://{host}:{port}"

    def _build_info(self) -> dict[str, Any]:
        det = self.detector
        class_names = getattr(det, "class_names", None)
        if class_names is None:
            class_names = getattr(det, "names", [])
        model = getattr(det, "model", None)
        runtime = getattr(model, "runtime_name", None) if model is not None else None
        if runtime is None:
            runtime = getattr(det, "runtime", None)

        names = list(class_names) if class_names is not None else []
        payload: dict[str, Any] = {
            "class_names": names,
            "detectable_classes": _detectable_classes(det, names),
            "runtime": runtime,
            "conf": getattr(det, "conf", None),
            "iou": getattr(det, "iou", None),
        }
        payload.update(self._identity)
        payload.update(self.info)
        return payload

    @contextmanager
    def _in_progress(self):
        """Count a request, so shutdown can wait for it to be logged and answered."""
        with self._idle:
            self._active += 1
        try:
            yield
        finally:
            with self._idle:
                self._active -= 1
                self._idle.notify_all()

    def _trace(self, request_id: str | None) -> dict[str, Any]:
        if request_id is None or not _REQUEST_ID_RE.fullmatch(request_id):
            request_id = uuid.uuid4().hex
        return {"request_id": request_id, **self._identity}

    def _write_log(self, trace: dict[str, Any], record: dict[str, Any]) -> None:
        """Append one request to the log. A failed write is reported, and the request answered."""
        if self.log_path is None:
            return
        now = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        try:
            line = json.dumps({"time": now, **trace, **record})
            with self._log_lock:
                if self._log_file is None:
                    raise ValueError("the log is closed")
                self._log_file.write(line + "\n")
                self._log_file.flush()
        except (OSError, TypeError, ValueError) as exc:
            _LOG.error("Could not log request %s to %s: %s", trace["request_id"], self.log_path, exc)

    def _run_warmup(self) -> None:
        warmup_fn = getattr(self.detector, "warmup", None)
        if callable(warmup_fn):
            warmup_fn()
            return
        self.detector(np.zeros((64, 64, 3), dtype=np.uint8))

    def start(self) -> InferenceServer:
        """Bind socket, start background serving thread, warm up, and mark ready."""
        if self.log_path is not None and self._log_file is None:
            # before binding, so a log that can't be written stops the server
            self._log_file = self.log_path.open("a", encoding="utf-8")
        if self._httpd is None:
            handler = _build_handler(self)
            self._httpd = _ThreadingHTTPServer((self.host, self.port), handler)
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._httpd.serve_forever,
                name="odii-inference-server",
                daemon=True,
            )
            self._thread.start()

        if self.warmup and not self.ready:
            try:
                self._run_warmup()
            except Exception:
                self.shutdown()
                raise

        self.ready = True
        return self

    def serve_forever(self) -> None:
        """Warm up, start serving, and block until interrupted or shut down."""
        self.start()
        try:
            while not self._stop_event.wait(timeout=0.5):
                continue
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        """Stop serving, close the listening socket, and join the server thread."""
        self.ready = False
        self._stop_event.set()
        httpd = self._httpd
        thread = self._thread
        self._httpd = None
        self._thread = None
        if httpd is not None:
            if thread is not None:
                httpd.shutdown()
                thread.join(timeout=5.0)
            httpd.server_close()
        with self._idle:
            self._idle.wait_for(lambda: self._active == 0, timeout=SHUTDOWN_GRACE)
        with self._log_lock:
            if self._log_file is not None:
                self._log_file.close()
                self._log_file = None

    def __enter__(self):
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.shutdown()


def serve(
    detector: Any,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    max_concurrency: int = 4,
    warmup: bool = True,
    info: dict[str, Any] | None = None,
    read_timeout: float = DEFAULT_READ_TIMEOUT,
    max_pending_reads: int | None = None,
    log_path: str | Path | None = None,
) -> None:
    """Serve ``detector`` over HTTP until interrupted.

    ``read_timeout`` bounds how long one request may take to upload (408 after that), and
    ``max_pending_reads`` how many are read and decoded at once, independently of
    ``max_concurrency``. Detectors backed by torch run one inference at a time.
    """
    InferenceServer(
        detector,
        host=host,
        port=port,
        max_concurrency=max_concurrency,
        warmup=warmup,
        info=info,
        read_timeout=read_timeout,
        max_pending_reads=max_pending_reads,
        log_path=log_path,
    ).serve_forever()
