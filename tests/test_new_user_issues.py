"""Regressions found by testing ODII as a new user."""

import json
import pickle

import numpy as np
import pytest

from odii import Detections, weights
from odii._opencv import explain
from odii.cli import main
from odii.io import export_coco_json, export_yolo_dir
from odii.pipeline import parse_names
from odii.registry import list_models, register, unregister


def test_long_comma_list_of_names_is_not_read_as_a_path():
    names = [f"class{i}" for i in range(80)]
    assert parse_names(",".join(names)) == names


@pytest.mark.parametrize("exporter", ["yolo", "coco"])
def test_exporters_warn_when_shape_is_width_height(tmp_path, exporter):
    dets = Detections([[10, 10, 800, 500]], [0.9], [0], class_names=["a"])
    export = export_yolo_dir if exporter == "yolo" else export_coco_json
    out = tmp_path / ("labels" if exporter == "yolo" else "labels.json")
    with pytest.warns(UserWarning, match=r"\(height, width\)"):
        export([("a.jpg", (900, 613), dets)], out)


def test_add_on_without_family_has_the_builtin_fields():
    register("test-bare-add-on", lambda **kw: None)
    try:
        entry = next(m for m in list_models() if m["name"] == "test-bare-add-on")
    finally:
        unregister("test-bare-add-on")
    assert entry["family"] == "custom" and entry["input_size"] is None


def test_missing_opencv_library_is_explained():
    error = ImportError("libxcb.so.1: cannot open shared object file")
    assert "apt-get install" in explain(error)
    assert explain(ImportError("No module named 'torch'")) is None
    assert explain(ImportError(explain(error))) == explain(error)  # not wrapped twice


def test_bad_batch_sizes_name_the_option(tmp_path, capsys):
    assert main(["bench", "yolox-s", "--batch-sizes", "1,x"]) == 2
    assert "--batch-sizes" in capsys.readouterr().err


def test_bundle_with_weights_says_to_leave_them_out(tmp_path):
    import odii

    (tmp_path / "odii.json").write_text(json.dumps({}))
    with pytest.raises(ValueError, match="holds its own weights"):
        odii.load(str(tmp_path), weights="w.pt")


def test_cuda_without_a_gpu_is_a_usage_error(monkeypatch):
    torch = pytest.importorskip("torch")
    from odii.device import resolve_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="NVIDIA"):
        resolve_device("cuda")


@pytest.mark.parametrize("error", [RuntimeError, pickle.UnpicklingError])
def test_old_format_checkpoint_needs_trust_unless_official(tmp_path, monkeypatch, error):
    torch = pytest.importorskip("torch")
    path = tmp_path / "old.pth"
    torch.save({"a": torch.ones(2)}, path, _use_new_zipfile_serialization=False)

    real_load = torch.load

    def newer_torch_load(f, *args, weights_only=True, **kwargs):
        if weights_only:
            raise error("a checkpoint that is not in the zipfile format")
        return real_load(f, *args, weights_only=False, **kwargs)

    monkeypatch.setattr(torch, "load", newer_torch_load)
    with pytest.raises(ValueError, match="old format"):
        weights.load_checkpoint(path)
    monkeypatch.setattr(weights, "_OFFICIAL_LEGACY_FILES", {weights.file_sha256(path)})
    assert weights.load_checkpoint(path)["a"].tolist() == [1.0, 1.0]


def test_loading_the_same_model_again_keeps_one_row_in_studio():
    from odii.ui.state import StudioState

    class Detector:
        class_names = ("a",)

        def __call__(self, image, conf=None, iou=None):
            return Detections.empty()

    state = StudioState()
    first = state.register_model(Detector(), target="model-a", weights="w.pth")
    again = state.register_model(Detector(), target="model-a", weights="w.pth")
    other = state.register_model(Detector(), target="model-a", weights="other.pth")
    assert again.id == first.id != other.id
    assert [m["id"] for m in state.list_models()] == [first.id, other.id]
    assert state.get_model(first.id).detector is again.detector


def test_exporters_accept_a_box_slightly_past_the_edge(tmp_path, recwarn):
    dets = Detections([[10, 10, 772, 433]], [0.9], [0], class_names=["a"])
    export_coco_json([("a.jpg", (432, 768), dets)], tmp_path / "labels.json")
    assert not [w for w in recwarn if "image_shape" in str(w.message)]


def test_add_on_without_family_is_still_recognised_as_dfine():
    from odii.tracking.run import _is_dfine

    class Pre:
        resize, normalize = "pil", False

    class Post:
        input_format = "detr_logits_cxcywh"

    class Detector:
        model_name, pre, post = "test-my-dfine", Pre(), Post()

    register("test-my-dfine", lambda **kw: None)
    try:
        assert _is_dfine(Detector())
    finally:
        unregister("test-my-dfine")


def test_yolox_boxes_stay_inside_the_image():
    from odii.models.yolox import YoloxPostprocessor
    from odii.stages import PreprocessMeta

    # centre x, y, width, height, objectness, then one class score: a box past every edge
    pred = np.array([[50, 40, 140, 100, 1.0, 1.0]], dtype=np.float32)
    meta = PreprocessMeta(orig_size=(80, 100), input_size=(80, 100), ratio=(1.0, 1.0))
    dets = YoloxPostprocessor(num_classes=1)(pred[None], meta, conf=0.5, iou=0.45)
    assert dets.xyxy.tolist() == [[0.0, 0.0, 100.0, 80.0]]


def test_uploading_the_same_file_again_keeps_one_row_in_studio():
    from odii.ui.state import StudioState

    class Detector:
        class_names = ("a",)

        def __call__(self, image, conf=None, iou=None):
            return Detections.empty()

    state = StudioState()

    def load_upload(content):
        path = state.new_model_upload("best.pth")
        path.write_bytes(content)
        return state.register_model(Detector(), target="model-a", weights=str(path))

    first = load_upload(b"one")
    assert load_upload(b"one").id == first.id
    assert load_upload(b"two").id != first.id
