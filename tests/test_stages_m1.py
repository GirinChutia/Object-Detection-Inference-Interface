import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import odii
from odii.detections import Detections
from odii.stages import Detector, ModelStage, Postprocessor, PreprocessMeta, Preprocessor


class _EchoModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.eval_calls = 0

    def eval(self):
        self.eval_calls += 1
        return super().eval()

    def forward(self, x):
        assert torch.is_inference_mode_enabled()
        assert not torch.is_grad_enabled()
        return x * 2.0


def test_model_stage_dual_input_returns_tensor_and_eval_once():
    mod = _EchoModule()
    stage = ModelStage(mod).to(torch.device("cpu"))
    calls_after_to = mod.eval_calls
    assert calls_after_to == 1
    assert stage.is_torch is True
    out_np = stage(np.ones((2, 3, 4, 4), dtype=np.float32))
    out_t = stage(torch.ones((2, 3, 4, 4), dtype=torch.float32))
    assert isinstance(out_np, torch.Tensor) and out_np.shape == (2, 3, 4, 4)
    assert isinstance(out_t, torch.Tensor) and out_t.shape == (2, 3, 4, 4)
    assert mod.eval_calls == calls_after_to


def test_model_stage_dtype_validation_and_no_weight_mutation():
    with pytest.raises(ValueError, match="dtype"):
        ModelStage(_EchoModule(), dtype="int8")
    mod = torch.nn.Conv2d(3, 3, 1)
    stage = ModelStage(mod, dtype="bf16").to(torch.device("cpu"))
    out = stage(np.ones((1, 3, 4, 4), dtype=np.float32))
    assert out.shape == (1, 3, 4, 4) and mod.weight.dtype == torch.float32


def test_detections_preserves_disagreement_and_meta_on_slice():
    near = Detections([[1, 1, 5, 5]], [0.2], [0], ["a"])
    d = Detections(
        [[0, 0, 10, 10], [5, 5, 20, 20]],
        [0.9, 0.3],
        [0, 1],
        ["a", "b"],
        disagreement=np.array([0.1, 0.6], np.float32),
        near_misses=near,
        meta={"model": "yolov7"},
    )
    sub = d[d.scores > 0.5]
    assert sub.disagreement.tolist() == pytest.approx([0.1])
    assert sub.meta == {"model": "yolov7"}
    assert sub.class_names == ["a", "b"]
    # mutating sliced meta must not mutate parent
    sub.meta["extra"] = 1
    assert "extra" not in d.meta

    # to_dict includes disagreement / meta only when present/non-empty
    as_dict = d.to_dict()
    assert as_dict["disagreement"] == pytest.approx([0.1, 0.6])
    assert as_dict["meta"] == {"model": "yolov7"}

    plain = Detections([[0, 0, 1, 1]], [0.8], [0], ["a"]).to_dict()
    assert set(plain.keys()) == {"boxes", "scores", "class_ids", "class_names"}


def test_detections_disagreement_length_mismatch():
    with pytest.raises(ValueError, match="disagreement"):
        Detections(
            [[0, 0, 10, 10]],
            [0.9],
            [0],
            ["a"],
            disagreement=np.array([0.1, 0.2], np.float32),
        )


def test_set_num_threads_and_torch_free():
    odii.set_num_threads(2)
    with pytest.raises(ValueError):
        odii.set_num_threads(0)
    with pytest.raises(ValueError):
        odii.set_num_threads(-1)
    # Calling set_num_threads in a fresh process must not import torch
    code = "import sys, odii; odii.set_num_threads(2); sys.exit(int('torch' in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_preprocess_meta_roi_offset_and_stage_batch_defaults():
    meta = PreprocessMeta((10, 10), (64, 64))
    assert meta.roi_offset == (0.0, 0.0)
    meta_roi = PreprocessMeta((10, 10), (64, 64), roi_offset=(12.0, 34.0))
    assert meta_roi.roi_offset == (12.0, 34.0)

    class _DummyPre(Preprocessor):
        def __call__(self, image, device):
            return np.zeros((1, 3, 4, 4), dtype=np.float32), PreprocessMeta(image.shape[:2], (4, 4))

    class _DummyPost(Postprocessor):
        def __call__(self, raw, meta, conf, iou):
            return Detections.empty()

    xs, metas = _DummyPre().pre_batch([np.zeros((8, 8, 3)), np.zeros((6, 6, 3))])
    assert xs.shape == (2, 3, 4, 4)
    assert len(metas) == 2

    dets = _DummyPost().post_batch(xs, metas, 0.5, 0.45)
    assert len(dets) == 2 and all(isinstance(x, Detections) for x in dets)


def test_detector_protocol_runtime_checkable():
    class _GoodDetector:
        def __call__(self, source, conf=None, iou=None):
            return Detections.empty()

    class _NotDetector:
        pass

    assert isinstance(_GoodDetector(), Detector)
    assert not isinstance(_NotDetector(), Detector)


def test_post_batch_slices_list_and_tuple_multi_outputs():
    seen = []

    class _MultiOutPost(Postprocessor):
        def __call__(self, raw, meta, conf, iou):
            seen.append(raw)
            return Detections.empty()

    metas = [PreprocessMeta((10, 10), (10, 10)), PreprocessMeta((12, 12), (12, 12))]
    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    b = np.array([[10.0], [20.0]], dtype=np.float32)

    dets_list = _MultiOutPost().post_batch([a, b], metas, 0.5, 0.45)
    assert len(dets_list) == 2
    assert isinstance(seen[0], list) and len(seen[0]) == 2
    np.testing.assert_array_equal(seen[0][0], a[0:1])
    np.testing.assert_array_equal(seen[0][1], b[0:1])
    np.testing.assert_array_equal(seen[1][0], a[1:2])
    np.testing.assert_array_equal(seen[1][1], b[1:2])

    seen.clear()
    dets_tuple = _MultiOutPost().post_batch((a, b), metas, 0.5, 0.45)
    assert len(dets_tuple) == 2
    assert isinstance(seen[0], tuple) and len(seen[0]) == 2
    np.testing.assert_array_equal(seen[0][0], a[0:1])
    np.testing.assert_array_equal(seen[0][1], b[0:1])
    np.testing.assert_array_equal(seen[1][0], a[1:2])
    np.testing.assert_array_equal(seen[1][1], b[1:2])
