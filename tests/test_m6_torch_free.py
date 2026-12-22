"""Torch-free audit for M6: shadow, HTML report and profiler."""

from __future__ import annotations

import subprocess
import sys


def test_m6_shadow_report_and_bench_never_import_torch():
    code = """
import sys, tempfile
from pathlib import Path

import numpy as np

import odii
from odii.detections import Detections


class Fake:
    class_names = ["cat"]

    def __call__(self, image, conf=None, iou=None, batch_size=8):
        return Detections([[1, 1, 9, 9]], [0.9], [0], self.class_names)


img = np.zeros((32, 32, 3), np.uint8)
with tempfile.TemporaryDirectory() as d:
    with odii.shadow(Fake(), Fake(), d) as s:
        s(img)
    assert s.stats["processed"] == 1
    odii.diff(Fake(), Fake(), [img], stages=True).to_html(Path(d) / "r.html")
    odii.bench(Fake(), img, runs=2, warmup=0).to_markdown()
assert "torch" not in sys.modules, "torch was imported"
"""
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
