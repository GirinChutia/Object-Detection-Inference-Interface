"""Accelerator fallback and exporter selection found by real onnxruntime runs."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from odii.runtime.onnx import OnnxStage


def _fake_ort(fail_provider):
    class Session:
        def __init__(self, path, providers):
            self.providers = providers

        def get_inputs(self):
            return [SimpleNamespace(name="images", type="tensor(float)")]

        def get_outputs(self):
            return [SimpleNamespace(name="output")]

        def run(self, names, feed):
            if self.providers[0] == fail_provider:
                raise RuntimeError("Error in building plan")
            return [feed["images"] + 1]

    return SimpleNamespace(
        InferenceSession=Session,
        get_available_providers=lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    )


def test_auto_selected_accelerator_falls_back_to_cpu(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort("CoreMLExecutionProvider"))
    (tmp_path / "m.onnx").write_bytes(b"x")
    stage = OnnxStage(tmp_path / "m.onnx")
    with pytest.warns(RuntimeWarning, match="falling back"):
        out = stage(np.zeros((1, 3, 2, 2), np.float32))
    assert out.max() == 1
    assert stage.session.providers == ["CPUExecutionProvider"]


def test_explicit_providers_are_not_overridden(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort("CoreMLExecutionProvider"))
    (tmp_path / "m.onnx").write_bytes(b"x")
    stage = OnnxStage(tmp_path / "m.onnx", providers=["CoreMLExecutionProvider"])
    with pytest.raises(RuntimeError, match="building plan"):
        stage(np.zeros((1, 3, 2, 2), np.float32))
