"""Importing the bundled model code must leave the program's logging setup alone."""

import subprocess
import sys

import pytest

pytest.importorskip("torch")

CODE = """
import importlib, logging
for name in (
    "odii._vendor.yolov3.models",
    "odii._vendor.yolov4.darknet2pytorch",
    "odii._vendor.yolov6.layers.common",
    "odii._vendor.yolov6.utils.events",
    "odii._vendor.yolov7.models.yolo",
    "odii._vendor.yolox.exp",
):
    importlib.import_module(name)
root = logging.getLogger()
print(len(root.handlers), root.level == logging.WARNING)
"""


def test_vendored_imports_do_not_configure_root_logging():
    out = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, check=True)
    assert out.stdout.split()[-2:] == ["0", "True"]
