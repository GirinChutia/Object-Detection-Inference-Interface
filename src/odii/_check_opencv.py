"""Imported first by subpackages that use OpenCV, so a missing system library is explained."""

from . import _opencv

_opencv.require()
