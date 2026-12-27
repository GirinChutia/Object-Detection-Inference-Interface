"""Say what to install when OpenCV can't load, as on a minimal Linux image."""

from __future__ import annotations

_LIBRARIES = ("libGL.so", "libxcb.so", "libglib-2.0.so", "libgthread-2.0.so")

_MESSAGE = (
    "OpenCV needs a system library that is missing ({error}). On Debian or Ubuntu run "
    "`apt-get install -y libgl1 libglib2.0-0 libxcb1`. On a server without a display you "
    "can instead replace opencv-python with opencv-python-headless: "
    "`pip uninstall -y opencv-python && pip install --force-reinstall --no-deps "
    '"opencv-python-headless<5"`.'
)


def require() -> None:
    """Import OpenCV, saying what to install if a system library is missing."""
    try:
        import cv2  # noqa: F401
    except ImportError as e:
        message = explain(e)
        if message is None:
            raise
        raise ImportError(message) from e


def explain(error: ImportError) -> str | None:
    """The message for ``error`` if a system library of OpenCV is missing, else None."""
    text = str(error)
    if text.startswith(_MESSAGE.split("(")[0]):  # already explained, further in
        return text
    if any(lib in text for lib in _LIBRARIES):
        return _MESSAGE.format(error=text)
    return None
