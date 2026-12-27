"""Torch-free audit for `odii.ui` package and live `UIServer` startup."""

from __future__ import annotations

import subprocess
import sys


def test_ui_import_and_server_startup_never_import_torch():
    code = """
import json
import sys
import urllib.request

import odii
from odii.ui import StudioState, UIServer, serve_ui

assert callable(serve_ui)
assert StudioState is not None

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with UIServer(host="127.0.0.1", port=0) as server:
    for path in ("/api/health", "/api/catalog", "/api/models", "/api/samples"):
        with opener.open(f"{server.url}{path}", timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert isinstance(data, dict)

for forbidden in ("torch", "torchvision", "transformers"):
    assert forbidden not in sys.modules, (
        f"Unexpected {forbidden} import: {sys.modules.get(forbidden)}"
    )
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"torch-free UI audit failed (rc={proc.returncode}):\n"
        f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
    )
