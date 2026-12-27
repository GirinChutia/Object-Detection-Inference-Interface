"""Local web studio backend for ODII (`odii ui`).

Torch-free at import time: importing ``odii.ui`` never imports ``torch``,
``torchvision``, ``transformers``, ``onnx``, ``onnxruntime``, or ``hotcoco``.
"""

from __future__ import annotations

from .server import UIServer, serve_ui
from .state import StudioState

__all__ = ["StudioState", "UIServer", "serve_ui"]
