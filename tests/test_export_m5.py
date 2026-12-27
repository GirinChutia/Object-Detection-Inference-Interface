"""Tests for M5 Task 2: odii.export() with fixed_size guard, allow_partial & diff parity."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import odii
from odii.pipeline import Pipeline
from odii.post import YoloNMS
from odii.pre import Letterbox
from odii.pre.hooks import PreHook, ROICrop
from odii.stages import ModelStage


class _StubModel(ModelStage):
    is_torch = True
    input_format = "rgb_float01_nchw"
    output_format = "yolo_xywh_obj_cls"
    num_classes = 80

    def __init__(self, pred: np.ndarray | None = None):
        super().__init__(module=None, dtype="fp32")
        if pred is None:
            pred = np.array(
                [[160.0, 160.0, 80.0, 80.0, 0.9, 0.9] + [0.0] * 79],
                dtype=np.float32,
            )
        self._pred = pred

    def to(self, device):
        self._device = device
        return self

    def __call__(self, x):
        return self._pred[None].copy()


class _FakeSession:
    def __init__(self, pred: np.ndarray):
        self._pred = pred

    def get_inputs(self):
        return [SimpleNamespace(name="images", type="tensor(float)")]

    def get_outputs(self):
        return [SimpleNamespace(name="output")]

    def run(self, output_names, feed_dict):
        return [self._pred[None].copy()]


class _CustomPreHook(PreHook):
    def __call__(self, image):
        return image


def _make_v7_pipeline(*, fixed_size: bool, pre_hooks=None, pred=None) -> Pipeline:
    pre = Letterbox(size=320)
    pre.fixed_size = fixed_size
    model = _StubModel(pred=pred)
    post = YoloNMS(agnostic=True)
    return Pipeline(
        pre,
        model,
        post,
        pre_hooks=pre_hooks,
        model_name="yolov7-stub",
        weights_sha256="deadbeef" * 8,
    )


def _dummy_exporter(export_pipe, onnx_path: Path, *, opset, dynamic_batch, half):
    onnx_path.write_bytes(b"fake-onnx-bytes")


def test_export_refuses_variable_fixed_size(tmp_path: Path):
    pipe = _make_v7_pipeline(fixed_size=False)
    out_dir = tmp_path / "bundle"
    with pytest.raises(ValueError, match="fixed_size=True"):
        odii.export(pipe, out_dir, _onnx_exporter=_dummy_exporter)
    assert not (out_dir / "model.onnx").exists()
    assert not (out_dir / "odii.json").exists()


def test_export_force_fixed_size_warns_and_does_not_mutate_caller(tmp_path: Path):
    pipe = _make_v7_pipeline(fixed_size=False)
    out_dir = tmp_path / "bundle"
    pred = pipe.model._pred
    session = _FakeSession(pred)
    img = np.zeros((240, 320, 3), dtype=np.uint8)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = odii.export(
            pipe,
            out_dir,
            force_fixed_size=True,
            verify=True,
            verify_images=[img],
            _onnx_exporter=_dummy_exporter,
            _verify_session=session,
        )

    assert result == out_dir
    assert pipe.pre.fixed_size is False
    assert any(issubclass(w.category, UserWarning) for w in caught)

    assert (out_dir / "odii.json").is_file()


def test_export_fail_fast_on_unserializable_hook(tmp_path: Path):
    pipe = _make_v7_pipeline(fixed_size=True, pre_hooks=[_CustomPreHook()])
    called = False

    def _tracking_exporter(export_pipe, onnx_path: Path, *, opset, dynamic_batch, half):
        nonlocal called
        called = True
        onnx_path.write_bytes(b"should-not-write")

    out_dir = tmp_path / "bundle"
    with pytest.raises(ValueError, match="allow_partial=True"):
        odii.export(pipe, out_dir, _onnx_exporter=_tracking_exporter)
    assert called is False
    assert not out_dir.exists()


def test_export_allow_partial_writes_partial_manifest(tmp_path: Path):
    pipe = _make_v7_pipeline(fixed_size=True, pre_hooks=[_CustomPreHook()])
    out_dir = tmp_path / "bundle"
    session = _FakeSession(pipe.model._pred)

    odii.export(
        pipe,
        out_dir,
        allow_partial=True,
        verify=True,
        _onnx_exporter=_dummy_exporter,
        _verify_session=session,
    )

    manifest = json.loads((out_dir / "odii.json").read_text(encoding="utf-8"))
    assert manifest["partial"] is True
    assert manifest["omitted_hooks"] == ["_CustomPreHook"]


def test_export_end_to_end_sha256_and_diff_parity(tmp_path: Path):
    from odii.weights import file_sha256

    pipe = _make_v7_pipeline(fixed_size=True)
    out_dir = tmp_path / "bundle_ok"
    session = _FakeSession(pipe.model._pred)
    img = np.random.default_rng(7).integers(0, 256, size=(320, 320, 3), dtype=np.uint8)

    result = odii.export(
        pipe,
        out_dir,
        verify=True,
        verify_images=[img],
        _onnx_exporter=_dummy_exporter,
        _verify_session=session,
    )

    assert result == out_dir
    onnx_path = out_dir / "model.onnx"
    manifest_path = out_dir / "odii.json"
    assert onnx_path.is_file()
    assert manifest_path.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["onnx_sha256"] == file_sha256(onnx_path)
    assert manifest["source_weights_sha256"] == "deadbeef" * 8
    assert manifest["partial"] is False

    # Verify broken session fails parity check with AssertionError.
    bad_dir = tmp_path / "bundle_bad"
    empty_pred = np.zeros((0, 85), dtype=np.float32)
    bad_session = _FakeSession(empty_pred)
    with pytest.raises(AssertionError, match="Regression detected"):
        odii.export(
            pipe,
            bad_dir,
            verify=True,
            verify_images=[img],
            _onnx_exporter=_dummy_exporter,
            _verify_session=bad_session,
        )


def test_export_module_is_torch_free_on_import(monkeypatch):
    monkeypatch.delitem(sys.modules, "odii.runtime.export", raising=False)
    had_torch = "torch" in sys.modules
    import odii.runtime.export  # noqa: F401

    if not had_torch:
        assert "torch" not in sys.modules


def test_unwrap_output_preserves_darknet_boxes_confs_pair():
    torch = pytest.importorskip("torch")
    from odii.runtime.export import _make_unwrap_output

    boxes = torch.zeros((1, 10, 1, 4))
    confs = torch.ones((1, 10, 80))

    class _PairModule(torch.nn.Module):
        def forward(self, x):
            return (boxes, confs)

    darknet_wrapped = _make_unwrap_output(_PairModule(), "darknet_boxes_confs")
    out_pair = darknet_wrapped(torch.zeros((1, 3, 32, 32)))
    assert isinstance(out_pair, tuple)
    assert len(out_pair) == 2
    assert out_pair[0] is boxes
    assert out_pair[1] is confs

    single_wrapped = _make_unwrap_output(_PairModule(), "yolo_xywh_obj_cls")
    out_single = single_wrapped(torch.zeros((1, 3, 32, 32)))
    assert out_single is boxes


def test_real_exporter_round_trip(tmp_path):
    """Runs the real torch -> ONNX -> onnxruntime path when the export extra is installed."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import torch

    from odii.pipeline import Pipeline
    from odii.post import YoloNMS
    from odii.pre import Letterbox

    class Head(torch.nn.Module):
        def forward(self, x):
            row = torch.tensor([320.0, 320.0, 100.0, 100.0, 0.9, 0.9, 0.05])
            return row.expand(x.shape[0], 1, 7) + x.mean(dim=(1, 2, 3)).view(-1, 1, 1) * 0

    pre, post = Letterbox(640), YoloNMS()
    pipe = Pipeline(
        pre, Head(), post, class_names=["a", "b"], device="cpu",
        model_input_format=pre.output_format, model_output_format=post.input_format,
    )
    out = odii.export(pipe, tmp_path / "bundle")
    assert len(odii.load(out, providers=["CPUExecutionProvider"])(np.zeros((64, 64, 3), np.uint8)))


def test_default_verify_image_covers_roi_beyond_input_size():
    from odii.runtime.export import _default_verify_images

    roi = (700, 100, 1200, 600)
    pipe = _make_v7_pipeline(fixed_size=True, pre_hooks=[ROICrop(roi)])
    (img,) = _default_verify_images(pipe)
    assert img.shape == (600, 1200, 3)
    assert ROICrop(roi)(img).shape == (500, 500, 3)

    (plain,) = _default_verify_images(_make_v7_pipeline(fixed_size=True))
    assert plain.shape == (320, 320, 3)


def test_export_default_verify_image_with_roi_beyond_input_size(tmp_path: Path):
    roi = (700, 100, 1200, 600)
    pipe = _make_v7_pipeline(fixed_size=True, pre_hooks=[ROICrop(roi)])
    out_dir = tmp_path / "bundle"

    odii.export(
        pipe,
        out_dir,
        verify=True,
        _onnx_exporter=_dummy_exporter,
        _verify_session=_FakeSession(pipe.model._pred),
    )

    assert (out_dir / "odii.json").is_file()


def test_anchor_decoder_exports_in_half_precision(tmp_path):
    """ONNX Runtime rejects a half-precision Range, so the grid is built before the cast."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from odii.models._heads import AnchorDecoder

    class Heads(torch.nn.Module):
        def forward(self, x):
            return [x[:, :6, :4, :4]]

    model = AnchorDecoder(Heads(), [[(10, 20)]], [1.0], "v7").eval().half()
    path = tmp_path / "half.onnx"
    kwargs = {"dynamo": False} if "dynamo" in torch.onnx.export.__code__.co_varnames else {}
    torch.onnx.export(model, torch.zeros(1, 6, 32, 32, dtype=torch.half), str(path),
                      opset_version=17, **kwargs)
    ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
