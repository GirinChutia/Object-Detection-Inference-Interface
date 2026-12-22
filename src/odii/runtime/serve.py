"""Zero-dependency lightweight HTTP inference worker built on stdlib http.server."""

from __future__ import annotations

import json
import logging
import threading
import time
from contextlib import nullcontext
from email import policy as email_policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from ..enhancers._chain import leaves
from ..pipeline import _detector_has_windowing, _display_image, _wraps_pipeline

_LOG = logging.getLogger(__name__)

MAX_BODY_BYTES = 50 * 1024 * 1024  # 50 MB
DEFAULT_READ_TIMEOUT = 30.0  # seconds
_TRUTHY_VALUES = frozenset({"1", "true", "yes"})


def _parse_multipart_image(content_type: str, body: bytes) -> bytes | None:
    """Extract the first uploaded file bytes from a multipart/form-data body."""
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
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
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid {name} parameter: {raw!r}") from exc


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


def _decode_image(detector: Any, data: bytes) -> np.ndarray:
    """Decode as ``Pipeline.__call__`` loads a file: keep depth only for ``Windowing``."""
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


def _build_handler(server_wrapper: InferenceServer) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        #: socket timeout for the request line, headers and response writes
        timeout = server_wrapper.read_timeout

        def log_message(self, format: str, *args: Any) -> None:
            # Suppress noisy stderr access logs by default.
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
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
            return b"".join(chunks)

        def _read_request(self, parsed, length: int):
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

            img = _decode_image(server_wrapper.detector, image_bytes)

            call_kwargs: dict[str, Any] = {}
            if conf is not None:
                call_kwargs["conf"] = conf
            if iou is not None:
                call_kwargs["iou"] = iou
            return img, call_kwargs, annotate

        def _predict(self, parsed) -> tuple[str, bytes]:
            length = self._content_length()
            slots = server_wrapper._read_slots
            if not slots.acquire(timeout=server_wrapper.read_timeout):
                raise _ClientError(503, "Server busy")
            try:
                img, call_kwargs, annotate = self._read_request(parsed, length)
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

            if annotate:
                annotated = dets.plot(_display_image(server_wrapper.detector, img))
                ok, encoded = cv2.imencode(".jpg", annotated)
                if not ok:
                    raise _ClientError(500, "Could not encode annotated image")
                return "image/jpeg", encoded.tobytes()
            return "application/json", json.dumps(dets.to_dict()).encode("utf-8")

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/predict":
                self._send_json(404, {"error": "Not found"})
                return

            try:
                content_type, body = self._predict(parsed)
            except _ClientError as exc:
                self._send_json(exc.status, {"error": str(exc)})
            except ConnectionError:
                self.close_connection = True
            except Exception:  # noqa: BLE001 - details go to the log, not the client
                _LOG.exception("Inference request failed")
                self._send_json(500, {"error": "Inference failed; see the server log"})
            else:
                self._send_bytes(200, content_type, body)

    return _Handler


class InferenceServer:
    """Lightweight threaded HTTP server wrapping any ODII ``Detector``."""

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
    ) -> None:
        if max_concurrency < 1:
            raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency}")
        if max_pending_reads is None:
            max_pending_reads = max(16, 4 * max_concurrency)
        if not read_timeout > 0:
            raise ValueError(f"read_timeout must be > 0, got {read_timeout}")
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

        payload: dict[str, Any] = {
            "class_names": list(class_names) if class_names is not None else [],
            "runtime": runtime,
            "conf": getattr(det, "conf", None),
            "iou": getattr(det, "iou", None),
        }
        payload.update(self.info)
        return payload

    def _run_warmup(self) -> None:
        warmup_fn = getattr(self.detector, "warmup", None)
        if callable(warmup_fn):
            warmup_fn()
            return
        self.detector(np.zeros((64, 64, 3), dtype=np.uint8))

    def start(self) -> InferenceServer:
        """Bind socket, start background serving thread, warm up, and mark ready."""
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
    ).serve_forever()
