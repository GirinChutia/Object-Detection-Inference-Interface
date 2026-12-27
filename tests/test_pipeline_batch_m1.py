import numpy as np
import pytest

torch = pytest.importorskip("torch")

import odii
from odii import Pipeline, registry
from odii.detections import Detections
from odii.post import YoloNMS
from odii.pre import Letterbox
from odii.stages import ModelStage, Postprocessor, PreprocessMeta, Preprocessor


class _CountingBatchModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.batch_sizes = []

    def forward(self, x):
        b = x.shape[0]
        self.batch_sizes.append(b)
        out = torch.zeros(b, 1, 6, device=x.device)
        out[:, 0] = torch.tensor([320, 320, 40, 40, 0.6, 1.0], device=x.device)
        return out


class _VarShapePre(Preprocessor):
    output_format = "rgb_float01_nchw"

    def __call__(self, image, device=None):
        h, w = image.shape[:2]
        th, tw = (32, 64) if w > h else (64, 32)
        return np.zeros((1, 3, th, tw), np.float32), PreprocessMeta((h, w), (th, tw), (tw / w, th / h))


class _LegacyTensorPre(Preprocessor):
    output_format = "rgb_float01_nchw"

    def __call__(self, image, device=None):
        return torch.zeros((1, 3, 64, 64), device=device), PreprocessMeta(image.shape[:2], (64, 64))


class _LegacyTensorPost(Postprocessor):
    input_format = "yolo_xywh_obj_cls"

    def __call__(self, raw, meta, conf, iou):
        assert isinstance(raw, torch.Tensor)
        return Detections([[0, 0, 10, 10]], [0.9], [0])


class _NonTorchModel(ModelStage):
    is_torch = False
    input_format = "rgb_float01_nchw"
    output_format = "yolo_xywh_obj_cls"

    def __call__(self, x):
        assert isinstance(x, np.ndarray)
        b = x.shape[0]
        out = np.zeros((b, 1, 6), np.float32)
        out[:, 0] = [320, 320, 40, 40, 0.8, 1.0]
        return out


def test_pipeline_batching_empty_and_conf_sentinel():
    mod = _CountingBatchModel()
    p = Pipeline(Letterbox(640), mod, YoloNMS(), class_names=["obj"], device="cpu",
                 conf=0.7, model_output_format="yolo_xywh_obj_cls")
    assert p([]) == [] and mod.batch_sizes == []

    img = np.zeros((100, 100, 3), np.uint8)
    assert len(p(img)) == 0            # pipeline default conf=0.7 filters out 0.6
    assert len(p(img, conf=0.5)) == 1  # call-time override keeps 0.6

    res = p([img] * 5, conf=0.5, batch_size=3)
    assert len(res) == 5 and all(len(d) == 1 and d.labels() == ["obj"] for d in res)
    assert mod.batch_sizes[-2:] == [3, 2]


def test_pipeline_mixed_shapes_preserves_order():
    mod = _CountingBatchModel()
    p = Pipeline(_VarShapePre(), mod, YoloNMS(), class_names=["obj"], device="cpu",
                 model_output_format="yolo_xywh_obj_cls")
    land, port = np.zeros((100, 200, 3), np.uint8), np.zeros((200, 100, 3), np.uint8)
    res = p([land, port, land], conf=0.5, batch_size=4)
    assert len(res) == 3 and sorted(mod.batch_sizes) == [1, 2]


def test_pipeline_legacy_custom_pre_and_post_and_warmup():
    mod = _CountingBatchModel()
    p = Pipeline(_LegacyTensorPre(), mod, _LegacyTensorPost(), class_names=["obj"], device="cpu",
                 model_output_format="yolo_xywh_obj_cls")
    p.warmup(n=2, shape=(64, 64))
    assert mod.batch_sizes == [1, 1]
    res = p([np.zeros((64, 64, 3), np.uint8)] * 2, batch_size=2)
    assert len(res) == 2 and mod.batch_sizes[-1] == 2


def test_pipeline_invalid_batch_size():
    p = Pipeline(Letterbox(640), _CountingBatchModel(), YoloNMS(), device="cpu",
                 model_output_format="yolo_xywh_obj_cls")
    with pytest.raises(ValueError, match="batch_size"):
        p([np.zeros((64, 64, 3), np.uint8)], batch_size=0)


def test_pipeline_non_torch_skips_resolve_device(monkeypatch):
    import odii.device as dev_mod

    def _boom(_):
        raise AssertionError("resolve_device must not be called for non-torch ModelStage")

    monkeypatch.setattr(dev_mod, "resolve_device", _boom)
    p = Pipeline(Letterbox(640), _NonTorchModel(), YoloNMS(), class_names=["obj"], device="cpu")
    assert p.device is None
    det = p(np.zeros((100, 100, 3), np.uint8))
    assert len(det) == 1 and det.labels() == ["obj"]


def test_api_load_forwards_dtype_and_fixed_size():
    captured = {}

    def _factory(weights=None, device="auto", class_names=None, **kw):
        captured.update(kw)
        return "ok"

    odii.register("test-m1-load", _factory, family="test")
    try:
        assert odii.load("test-m1-load", dtype="fp16", fixed_size=True) == "ok"
        assert captured == {"dtype": "fp16", "fixed_size": True}
    finally:
        registry.unregister("test-m1-load")


def test_api_load_minimal_factory_without_dtype_or_kwargs():
    def _minimal_factory(weights=None, device="auto", class_names=None):
        return (weights, device, class_names)

    odii.register("test-m1-minimal", _minimal_factory, family="test")
    try:
        assert odii.load("test-m1-minimal", weights="w.pt", device="cpu") == ("w.pt", "cpu", None)
    finally:
        registry.unregister("test-m1-minimal")


def test_pipeline_model_setter_rolls_back_on_to_error():
    orig_model = ModelStage(_CountingBatchModel(), output_format="yolo_xywh_obj_cls")
    p = Pipeline(Letterbox(640), orig_model, YoloNMS(), device="cpu")

    class _FailingStage(ModelStage):
        output_format = "yolo_xywh_obj_cls"

        def to(self, device):
            raise ValueError("unsupported dtype")

    with pytest.raises(ValueError, match="unsupported dtype"):
        p.model = _FailingStage()

    assert p.model is orig_model
