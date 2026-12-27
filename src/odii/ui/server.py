"""Zero-dependency HTTP/SSE studio server built on stdlib ``http.server``."""

from __future__ import annotations

import ipaddress
import json
import logging
import mimetypes
import queue
import re
import sys
import threading
import webbrowser
from collections.abc import Iterable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import TracebackType
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse, urlsplit

from . import api
from .state import APIError, StudioState

_LOG = logging.getLogger(__name__)

MAX_MODEL_BYTES = 4 * 1024**3
MAX_BODY_BYTES = 200 * 1024 * 1024  # 200 MB (allows video uploads)
_RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)$")
_CHUNK_SIZE = 64 * 1024
_SOCKET_TIMEOUT = 30.0
_UPLOAD_SOCKET_TIMEOUT = 120.0
_SSE_SOCKET_TIMEOUT = 60.0
_DEV_ORIGINS_PORTS = frozenset({5173, 4173})

_MIME_OVERRIDES = {
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json; charset=utf-8",
    ".wasm": "application/wasm",
    ".woff2": "font/woff2",
    ".ogv": "video/ogg",
    ".ogg": "video/ogg",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".m4v": "video/mp4",
    ".webp": "image/webp",
}

_FALLBACK_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>ODII Studio</title>
  <style>
    body {
      margin: 0; font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
      background: #17211f; color: #f1e7d6;
      display: grid; place-items: center; min-height: 100vh;
    }
    main {
      max-width: 560px; padding: 28px 32px;
      background: #273632; border: 1px solid #34423e; border-radius: 10px;
    }
    h1 { margin: 0 0 10px; font-size: 22px; color: #f1e7d6; }
    p { margin: 0 0 12px; color: #c9c3b4; line-height: 1.5; font-size: 14px; }
    code {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      background: #17211f; color: #a5e6be; padding: 2px 6px; border-radius: 4px;
    }
  </style>
</head>
<body>
  <main>
    <h1>ODII Studio API is running</h1>
    <p>Static frontend assets were not found in <code>src/odii/ui/static/index.html</code>.</p>
    <p>Build the frontend (e.g. <code>cd frontend &amp;&amp; npm run build</code>) or run the Vite
       dev server proxying <code>/api</code> to this process.</p>
    <p>Health check: <a href="/api/health" style="color:#a5e6be">/api/health</a></p>
  </main>
</body>
</html>
"""


def _guess_mime(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _MIME_OVERRIDES:
        return _MIME_OVERRIDES[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _parse_range(header: str, size: int) -> tuple[int, int] | None:
    """Parse a single HTTP byte range header; return ``(start, end)`` inclusive or ``None``."""
    match = _RANGE_RE.match(header.strip())
    if not match:
        return None
    start_s, end_s = match.groups()
    if not start_s and not end_s:
        return None
    if start_s and end_s:
        start = int(start_s)
        end = min(int(end_s), size - 1)
    elif start_s:
        start = int(start_s)
        end = size - 1
    else:
        suffix = int(end_s)
        if suffix <= 0:
            return None
        start = max(0, size - suffix)
        end = size - 1
    if start >= size or start > end or start < 0:
        return None
    return start, end


def _is_loopback(host: str | None) -> bool:
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _hostname(netloc: str) -> str | None:
    try:
        return urlsplit(f"//{netloc}").hostname
    except ValueError:
        return None


def _safe_header_filename(filename: str) -> str:
    name = Path(filename.replace("\\", "/")).name
    cleaned = name.replace("\r", "").replace("\n", "").replace('"', "").replace("\\", "")
    cleaned = "".join(c for c in cleaned if 32 <= ord(c) != 127)
    return cleaned or "download"


def _sanitize_origin(origin: str, host: str) -> str | None:
    if "\r" in origin or "\n" in origin or "\r" in host or "\n" in host:
        return None
    try:
        parsed = urlsplit(origin)
        port = parsed.port
    except ValueError:
        return None
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.netloc
        or parsed.path
        or parsed.query
        or parsed.fragment
        or "@" in parsed.netloc
    ):
        return None
    if not (
        parsed.netloc == host
        or (
            port in _DEV_ORIGINS_PORTS
            and _is_loopback(parsed.hostname)
            and _is_loopback(_hostname(host))
        )
    ):
        return None
    return f"{parsed.scheme}://{parsed.netloc}".replace("\r", "").replace("\n", "")


class _ThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _build_handler(server_wrapper: UIServer) -> type[BaseHTTPRequestHandler]:
    state = server_wrapper.state
    static_dir = server_wrapper.static_dir
    local_only = _is_loopback(server_wrapper.host)
    allowed = server_wrapper.allowed_hosts

    class _Handler(BaseHTTPRequestHandler):
        timeout = _SOCKET_TIMEOUT

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _refusal(self) -> str | None:
            """Why not to answer this request, or None. It refuses requests that other websites make
            through the user's browser.

            Studio can read local files and load models, and a model may run code, so a page
            the user happens to visit must not reach it.
            """
            sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sec_fetch_site == "cross-site":
                return "ODII Studio doesn't answer cross-site requests."
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            # A site can point its own name at Studio (DNS rebinding), so bound to this computer
            # or given a list, Studio answers only to names it knows. A container has to bind
            # 0.0.0.0, and relies on the list.
            name = _hostname(host)
            if host and not (_is_loopback(name) or name in allowed):
                if local_only:
                    return f"ODII Studio only answers on this computer, not as {host}."
                if allowed:
                    return f"ODII Studio isn't set up to answer as {host}."
            if origin is not None and not self._own_origin(origin, host):
                return "ODII Studio doesn't answer requests from other websites."
            return None

        def _refused(self) -> bool:
            message = self._refusal()
            if message is None:
                return False
            self.close_connection = True  # the body, if any, stays unread
            self._send_error_json(403, message, "FORBIDDEN")
            return True

        @staticmethod
        def _own_origin(origin: str, host: str) -> bool:
            return _sanitize_origin(origin, host) is not None

        def _add_cors(self) -> None:
            origin = self.headers.get("Origin")
            if origin is None or self._refusal() is not None:
                return
            clean_origin = _sanitize_origin(origin, self.headers.get("Host", ""))
            if clean_origin is None:
                return
            self.send_header("Access-Control-Allow-Origin", clean_origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header(
                "Access-Control-Allow-Headers",
                "Content-Type, Range, X-Requested-With",
            )
            self.send_header(
                "Access-Control-Expose-Headers",
                "Content-Disposition, Content-Range, Accept-Ranges",
            )

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self._add_cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_error_json(self, status: int, message: str, code: str) -> None:
            self._send_json(status, {"error": message, "code": code})

        def _send_bytes(
            self,
            status: int,
            content_type: str,
            body: bytes,
            *,
            filename: str | None = None,
        ) -> None:
            self.send_response(status)
            self._add_cors()
            self.send_header("Content-Type", content_type)
            if filename:
                safe = _safe_header_filename(filename)
                self.send_header("Content-Disposition", f'attachment; filename="{safe}"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_file(
            self,
            path: Path,
            *,
            content_type: str | None = None,
            filename: str | None = None,
            allow_range: bool = True,
        ) -> None:
            if not path.is_file():
                self._send_error_json(404, "File not found", "NOT_FOUND")
                return
            size = path.stat().st_size
            ctype = content_type or _guess_mime(path)
            range_hdr = self.headers.get("Range") if allow_range else None

            start, end = 0, max(0, size - 1)
            status = 200
            if range_hdr and size > 0:
                parsed = _parse_range(range_hdr, size)
                if parsed is None:
                    self.send_response(416)
                    self._add_cors()
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                start, end = parsed
                status = 206

            length = (end - start + 1) if size > 0 else 0
            self.send_response(status)
            self._add_cors()
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            if filename:
                safe = _safe_header_filename(filename)
                self.send_header("Content-Disposition", f'attachment; filename="{safe}"')
            self.send_header("Content-Length", str(length))
            self.end_headers()

            if length == 0:
                return
            try:
                with path.open("rb") as fh:
                    fh.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = fh.read(min(_CHUNK_SIZE, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

        def _read_body(self) -> bytes:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                return b""
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise APIError(400, "Invalid Content-Length header", code="BAD_REQUEST") from exc
            if length < 0:
                raise APIError(400, "Invalid Content-Length header", code="BAD_REQUEST")
            if length > MAX_BODY_BYTES:
                raise APIError(413, "Request body too large", code="BAD_REQUEST")
            if length == 0:
                return b""
            try:
                return self.rfile.read(length)
            except TimeoutError as exc:
                self.close_connection = True
                raise APIError(408, "Request body read timed out", code="TIMEOUT") from exc

        def _read_json(self) -> dict[str, Any]:
            body = self._read_body()
            if not body:
                return {}
            try:
                data = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise APIError(400, f"Invalid JSON body: {exc}", code="BAD_REQUEST") from exc
            if not isinstance(data, dict):
                raise APIError(400, "JSON body must be an object", code="BAD_REQUEST")
            return data

        def _stream_track_sse(self, job_id: str) -> None:
            job = state.get_track_job(job_id)
            try:
                self.connection.settimeout(_SSE_SOCKET_TIMEOUT)
            except OSError:
                pass
            self.send_response(200)
            self._add_cors()
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self.close_connection = True

            try:
                while True:
                    try:
                        item = job.events.get(timeout=0.5)
                    except queue.Empty:
                        if job.done and job.events.empty():
                            break
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        continue
                    if item is None:
                        break
                    event_name, data = item
                    payload = f"event: {event_name}\ndata: {json.dumps(data)}\n\n".encode()
                    self.wfile.write(payload)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                job.cancel_event.set()
            finally:
                self.close_connection = True

        def _serve_static(self, req_path: str) -> None:
            decoded = unquote(req_path)
            if "\x00" in req_path or "\x00" in decoded:
                self._send_error_json(400, "Invalid path", "BAD_REQUEST")
                return
            rel = decoded.lstrip("/")
            index_file = static_dir / "index.html"
            if not static_dir.is_dir() or not index_file.is_file():
                body = _FALLBACK_HTML.encode("utf-8")
                self._send_bytes(200, "text/html; charset=utf-8", body)
                return

            static_root = static_dir.resolve()
            if rel:
                candidate = (static_root / rel).resolve()
                try:
                    candidate.relative_to(static_root)
                except ValueError:
                    self._send_error_json(404, "Not found", "NOT_FOUND")
                    return
                if candidate.is_file():
                    self._send_file(candidate, allow_range=False)
                    return

            # SPA fallback for client-side routes.
            self._send_file(index_file, content_type="text/html; charset=utf-8", allow_range=False)

        def _receive_model(self, filename: str) -> dict[str, Any]:
            """Write the request body to a temporary file as it arrives; weights can be large."""
            try:
                left = int(self.headers.get("Content-Length", ""))
            except ValueError as exc:
                raise APIError(400, "Invalid Content-Length header", code="BAD_REQUEST") from exc
            if not 0 < left <= MAX_MODEL_BYTES:
                self.close_connection = True
                raise APIError(413 if left > 0 else 400,
                               "The file is empty" if left <= 0 else "The file is over 4 GB. Type "
                               "its path instead.", code="BAD_REQUEST")
            try:
                path = state.new_model_upload(filename)
            except APIError:
                self.close_connection = True
                raise
            prev_timeout = self.connection.gettimeout()
            try:
                self.connection.settimeout(_UPLOAD_SOCKET_TIMEOUT)
                with path.open("wb") as out:
                    while left:
                        chunk = self.rfile.read(min(left, 1 << 20))
                        if not chunk:
                            break
                        out.write(chunk)
                        left -= len(chunk)
            except TimeoutError as exc:
                self.close_connection = True
                path.unlink(missing_ok=True)
                raise APIError(408, "The upload timed out", code="TIMEOUT") from exc
            except Exception:
                path.unlink(missing_ok=True)
                raise
            finally:
                try:
                    self.connection.settimeout(prev_timeout)
                except OSError:
                    pass
            if left:
                path.unlink(missing_ok=True)
                raise APIError(400, "The upload was cut off", code="BAD_REQUEST")
            return {"path": str(path), "name": path.name}

        def do_OPTIONS(self) -> None:
            if self._refused():
                return
            self.send_response(204)
            self._add_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            if self._refused():
                return
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)
            try:
                if path == "/api/health":
                    self._send_json(200, api.handle_health(state))
                    return
                if path == "/api/catalog":
                    self._send_json(200, api.handle_catalog(state))
                    return
                if path == "/api/models":
                    self._send_json(200, api.handle_list_models(state))
                    return
                if path == "/api/samples":
                    self._send_json(200, api.handle_list_samples(state))
                    return
                if path.startswith("/api/samples/"):
                    sample_id = unquote(path[len("/api/samples/") :])
                    if not sample_id or "/" in sample_id or ".." in sample_id:
                        raise APIError(404, "Sample not found", code="NOT_FOUND")
                    rec = state.get_sample(sample_id)
                    self._send_file(rec.path)
                    return
                if path.startswith("/api/media/"):
                    media_id = unquote(path[len("/api/media/") :])
                    if not media_id or "/" in media_id or ".." in media_id:
                        raise APIError(404, "Media not found", code="NOT_FOUND")
                    rec = state.get_upload(media_id)
                    self._send_file(rec.path)
                    return
                if path.startswith("/api/track/") and path.endswith("/stream"):
                    job_id = path[len("/api/track/") : -len("/stream")]
                    if not job_id or "/" in job_id or ".." in job_id:
                        raise APIError(404, "Tracking job not found", code="NOT_FOUND")
                    self._stream_track_sse(job_id)
                    return
                if path.startswith("/api/track/") and path.endswith("/download"):
                    job_id = path[len("/api/track/") : -len("/download")]
                    if not job_id or "/" in job_id or ".." in job_id:
                        raise APIError(404, "Tracking job not found", code="NOT_FOUND")
                    fmt = (query.get("format") or ["jsonl"])[0].lower().strip()
                    ctype, fname, fpath = api.handle_track_download(state, job_id, fmt)
                    self._send_file(fpath, content_type=ctype, filename=fname)
                    return
                if path.startswith("/api/"):
                    self._send_error_json(404, f"Unknown endpoint: {path}", "NOT_FOUND")
                    return
                self._serve_static(path)
            except APIError as exc:
                self._send_error_json(exc.status, str(exc), exc.code)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                self.close_connection = True
            except Exception:  # noqa: BLE001
                _LOG.exception("UI GET request failed: %s", path)
                self._send_error_json(500, "Internal server error", "INTERNAL")

        def do_POST(self) -> None:
            if self._refused():
                return
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)
            content_type = self.headers.get("Content-Type", "")
            try:
                if path == "/api/models/load":
                    payload = self._read_json()
                    self._send_json(200, api.handle_load_model(state, payload))
                    return
                if path == "/api/models/inspect":
                    payload = self._read_json()
                    self._send_json(200, api.handle_inspect_model(state, payload))
                    return
                if path == "/api/models/upload":
                    self._send_json(200, self._receive_model((query.get("name") or [""])[0]))
                    return
                if path == "/api/media/upload":
                    body = self._read_body()
                    self._send_json(200, api.handle_upload_media(state, content_type, body))
                    return
                if path == "/api/predict":
                    payload = self._read_json()
                    self._send_json(200, api.handle_predict(state, payload))
                    return
                if path == "/api/export-annotations":
                    payload = self._read_json()
                    ctype, fname, body = api.handle_export_annotations(state, payload)
                    self._send_bytes(200, ctype, body, filename=fname)
                    return
                if path == "/api/diff":
                    payload = self._read_json()
                    self._send_json(200, api.handle_diff(state, payload))
                    return
                if path == "/api/track/start":
                    payload = self._read_json()
                    self._send_json(200, api.handle_track_start(state, payload))
                    return
                if path == "/api/track/frame":
                    body = self._read_body()
                    self._send_json(
                        200, api.handle_track_frame(state, query, content_type, body)
                    )
                    return
                if path.startswith("/api/track/") and path.endswith("/cancel"):
                    job_id = path[len("/api/track/") : -len("/cancel")]
                    if not job_id or "/" in job_id or ".." in job_id:
                        raise APIError(404, "Tracking job not found", code="NOT_FOUND")
                    self._send_json(200, api.handle_track_cancel(state, job_id))
                    return
                if path == "/api/bench":
                    payload = self._read_json()
                    self._send_json(200, api.handle_bench(state, payload))
                    return
                if path == "/api/export-model":
                    payload = self._read_json()
                    self._send_json(200, api.handle_export_model(state, payload))
                    return
                self._send_error_json(404, f"Unknown endpoint: {path}", "NOT_FOUND")
            except APIError as exc:
                self._send_error_json(exc.status, str(exc), exc.code)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                self.close_connection = True
            except Exception:  # noqa: BLE001
                _LOG.exception("UI POST request failed: %s", path)
                self._send_error_json(500, "Internal server error", "INTERNAL")

        def do_DELETE(self) -> None:
            if self._refused():
                return
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path.startswith("/api/models/"):
                    model_id = unquote(path[len("/api/models/") :])
                    if not model_id or "/" in model_id:
                        raise APIError(404, "Model not found", code="NOT_FOUND")
                    self._send_json(200, api.handle_delete_model(state, model_id))
                    return
                self._send_error_json(404, f"Unknown endpoint: {path}", "NOT_FOUND")
            except APIError as exc:
                self._send_error_json(exc.status, str(exc), exc.code)
            except Exception:  # noqa: BLE001
                _LOG.exception("UI DELETE request failed: %s", path)
                self._send_error_json(500, "Internal server error", "INTERNAL")

    return _Handler


class UIServer:
    """Threaded local HTTP/SSE server backing ``odii ui``."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 7860,
        samples_dir: str | Path | None = None,
        weights_dir: str | Path | None = None,
        static_dir: str | Path | None = None,
        root_dir: str | Path | None = None,
        state: StudioState | None = None,
        allowed_hosts: Iterable[str] | None = None,
    ) -> None:
        self.host = host
        self.allowed_hosts = frozenset(h.lower() for h in allowed_hosts or ())
        self.port = port
        self.static_dir = Path(static_dir) if static_dir else Path(__file__).parent / "static"
        self.state = state or StudioState(
            samples_dir=samples_dir,
            weights_dir=weights_dir,
            root_dir=root_dir,
        )
        self._httpd: _ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    @property
    def server_address(self) -> tuple[str, int]:
        if self._httpd is not None:
            host, port = self._httpd.server_address[:2]
            return str(host), int(port)
        return self.host, self.port

    @property
    def url(self) -> str:
        host, port = self.server_address
        return f"http://{host}:{port}"

    def start(self) -> UIServer:
        if self._httpd is None:
            if not _is_loopback(self.host):
                _LOG.warning(
                    "ODII Studio bound to non-loopback host %s without authentication or TLS.",
                    self.host,
                )
            handler = _build_handler(self)
            self._httpd = _ThreadingHTTPServer((self.host, self.port), handler)
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._httpd.serve_forever,
                name="odii-ui-server",
                daemon=True,
            )
            self._thread.start()
        return self

    def serve_forever(self, *, open_browser: bool = False) -> None:
        self.start()
        if not _is_loopback(self.host):
            print(
                f"WARNING: ODII Studio is bound to non-loopback host {self.host!r} "
                "without authentication or TLS.",
                file=sys.stderr,
                flush=True,
            )
        # 0.0.0.0 is where it listens, not an address to open
        url = self.url
        if self.host in ("0.0.0.0", "::", ""):
            url = f"http://localhost:{self.server_address[1]}"
        print(f"ODII Studio running at {url}", flush=True)
        if open_browser:
            threading.Timer(0.25, lambda: webbrowser.open(url)).start()
        try:
            while not self._stop_event.wait(timeout=0.5):
                continue
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()

    def shutdown(self) -> None:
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
        self.state.cleanup()

    def __enter__(self):
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.shutdown()


def serve_ui(
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
    open_browser: bool = True,
    samples_dir: str | Path | None = None,
    weights_dir: str | Path | None = None,
    initial_detector: Any = None,
    initial_target: str | None = None,
    initial_weights: str | None = None,
    initial_device: str | None = None,
    initial_options: dict[str, Any] | None = None,
    initial_models: Iterable[dict[str, Any]] | None = None,
    allowed_hosts: Iterable[str] | None = None,
) -> None:
    """Start ODII Studio and block until interrupted."""
    server = UIServer(
        host=host,
        port=port,
        samples_dir=samples_dir,
        weights_dir=weights_dir,
        allowed_hosts=allowed_hosts,
    )
    if initial_detector is not None and initial_target:
        server.state.register_model(
            initial_detector,
            target=initial_target,
            weights=initial_weights,
            device=initial_device,
            options=initial_options,
        )
    for spec in initial_models or ():
        server.state.register_model(
            spec["detector"],
            target=spec["target"],
            weights=spec.get("weights"),
            device=spec.get("device"),
            label=spec.get("label"),
            options=spec.get("options"),
        )
    server.serve_forever(open_browser=open_browser)
