"""Zero-dependency lightweight HTTP inference worker built on stdlib http.server."""

from __future__ import annotations

import json
import threading
from email import policy as email_policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

MAX_BODY_BYTES = 50 * 1024 * 1024  # 50 MB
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


class _ThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _build_handler(server_wrapper: InferenceServer) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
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

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/predict":
                self._send_json(404, {"error": "Not found"})
                return

            length_header = self.headers.get("Content-Length")
            if length_header is None:
                self._send_json(400, {"error": "Missing Content-Length header"})
                return
            try:
                content_length = int(length_header)
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length header"})
                return
            if content_length <= 0:
                self._send_json(400, {"error": "Empty request body"})
                return
            if content_length > MAX_BODY_BYTES:
                self._send_json(413, {"error": "Request body too large"})
                return

            raw_body = self.rfile.read(content_length)
            if not raw_body:
                self._send_json(400, {"error": "Empty request body"})
                return

            query = parse_qs(parsed.query)
            try:
                conf = _parse_float_param(query, "conf")
                iou = _parse_float_param(query, "iou")
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            annotate = _parse_bool_param(query, "annotate")

            content_type = self.headers.get("Content-Type", "")
            if content_type.lower().startswith("multipart/form-data"):
                image_bytes = _parse_multipart_image(content_type, raw_body)
                if not image_bytes:
                    self._send_json(400, {"error": "No image file found in multipart body"})
                    return
            else:
                image_bytes = raw_body

            img = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                self._send_json(400, {"error": "Could not decode image"})
                return

            call_kwargs: dict[str, Any] = {}
            if conf is not None:
                call_kwargs["conf"] = conf
            if iou is not None:
                call_kwargs["iou"] = iou

            with server_wrapper._semaphore:
                dets = server_wrapper.detector(img, **call_kwargs)

            if annotate:
                annotated = dets.plot(img)
                ok, encoded = cv2.imencode(".jpg", annotated)
                if not ok:
                    self._send_json(500, {"error": "Could not encode annotated image"})
                    return
                self._send_bytes(200, "image/jpeg", encoded.tobytes())
                return

            self._send_json(200, dets.to_dict())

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
    ) -> None:
        if max_concurrency < 1:
            raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency}")
        self.detector = detector
        self.host = host
        self.port = port
        self.max_concurrency = max_concurrency
        self.warmup = warmup
        self.info = dict(info) if info is not None else {}
        self.ready: bool = False

        self._semaphore = threading.Semaphore(max_concurrency)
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
) -> None:
    """Serve ``detector`` over HTTP until interrupted."""
    InferenceServer(
        detector,
        host=host,
        port=port,
        max_concurrency=max_concurrency,
        warmup=warmup,
        info=info,
    ).serve_forever()
