"""odii.load("model.onnx") for YOLO-style files, with a fake ONNX Runtime session (no network)."""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import odii

# A 200x100 (w x h) image letterboxed to 64x64: ratio 0.32, 16 px of padding above.
IMAGE = np.zeros((100, 200, 3), dtype=np.uint8)
BOX_INPUT = (16.0, 24.0, 48.0, 40.0)  # x1, y1, x2, y2 in input pixels
BOX_IMAGE = (50.0, 25.0, 150.0, 75.0)  # the same box in image pixels
CENTRE = (32.0, 32.0, 32.0, 16.0)  # cx, cy, w, h of BOX_INPUT


class Session:
    def __init__(self, row, shape=(1, 3, 64, 64), meta=None, outputs=1):
        self.row, self.meta, self.n_outputs = row, meta or {}, outputs
        self.shape, self.batches = list(shape), []

    def get_inputs(self):
        return [SimpleNamespace(name="images", shape=self.shape, type="tensor(float)")]

    def get_outputs(self):
        return [SimpleNamespace(name=f"out{i}") for i in range(self.n_outputs)]

    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map=self.meta)

    def run(self, names, feed):
        n = len(feed["images"])
        self.batches.append(n)
        return [np.repeat(self.row[None], n, axis=0)]


def v5(classes=2, rows=2000):
    out = np.zeros((rows, 5 + classes), dtype=np.float32)
    out[0, :5] = (*CENTRE, 0.9)
    out[0, 4 + classes] = 1.0  # the last class
    return out


def v8(classes=2, anchors=100):
    out = np.zeros((4 + classes, anchors), dtype=np.float32)
    out[:4, 0] = CENTRE
    out[3 + classes, 0] = 0.9
    return out


def end_to_end(rows=300):
    out = np.zeros((rows, 6), dtype=np.float32)
    out[0] = (*BOX_INPUT, 0.9, 1)
    return out


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "model.onnx"
    path.write_bytes(b"")

    def load(session, **kwargs):
        return odii.load(path, _session=session, **kwargs)

    return load


NAMES = {"names": "{0: 'cat', 1: 'dog'}"}


@pytest.mark.parametrize("output", [v5(), v8(), end_to_end()], ids=["v5", "v8", "end-to-end"])
def test_each_layout_maps_boxes_back_to_the_image(model, output):
    dets = model(Session(output, meta=NAMES))(IMAGE)
    assert dets.labels() == ["dog"]
    np.testing.assert_allclose(dets.xyxy, [BOX_IMAGE], atol=1e-4)
    np.testing.assert_allclose(dets.scores, [0.9], atol=1e-6)


@pytest.mark.parametrize("output", [v5(classes=1), v8(classes=1)], ids=["v5", "v8"])
def test_one_class(model, output):
    det = model(Session(output, meta={"names": "{0: 'drone'}"}))
    assert det(IMAGE).labels() == ["drone"]


def test_names_are_ordered_by_class_id(model):
    det = model(Session(v8(), meta={"names": "{1: 'dog', 0: 'cat'}"}))
    assert det.class_names == ["cat", "dog"]


def test_class_names_can_be_given_or_inferred(model):
    assert model(Session(v8()), class_names=["a", "b"])(IMAGE).labels() == ["b"]
    assert model(Session(v8())).class_names == ["0", "1"]
    assert model(Session(v5())).class_names == ["0", "1"]
    with pytest.raises(ValueError, match="pass class_names"):
        model(Session(end_to_end()))


def test_conf_filters(model):
    det = model(Session(end_to_end(), meta=NAMES))
    assert len(det(IMAGE, conf=0.95)) == 0


def test_load_sets_conf_and_iou(model):
    det = model(Session(v8()), conf=0.2, iou=0.7)
    assert (det.conf, det.iou) == (0.2, 0.7)


def test_fixed_batch_model_runs_once_per_image(model):
    session = Session(v8(), meta=NAMES)
    det = model(session)
    session.batches.clear()
    assert [len(d) for d in det([IMAGE, IMAGE])] == [1, 1]
    assert session.batches == [1, 1]


def test_dynamic_batch_and_size(model):
    session = Session(v8(), shape=("batch", 3, "h", "w"), meta={**NAMES, "imgsz": "[64, 64]"})
    det = model(session)
    session.batches.clear()
    assert [len(d) for d in det([IMAGE, IMAGE])] == [1, 1]
    assert session.batches == [2]


def test_agpl_licence_is_reported(model):
    meta = {**NAMES, "license": "AGPL-3.0 License (https://ultralytics.com/license)"}
    with pytest.warns(UserWarning, match="AGPL-3.0"):
        det = model(Session(v8(), meta=meta))
    assert det.weights_license.startswith("AGPL-3.0")


def test_no_warning_without_a_gpl_licence(model):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert model(Session(v8(), meta=NAMES)).weights_license is None


@pytest.mark.parametrize(
    ("session", "message"),
    [
        (Session(v8(), outputs=2), "not a plain detection model"),
        (Session(v8(), meta={"task": "segment"}), "not a plain detection model"),
        (Session(v8(), shape=(1, 3, 64, 96)), "only square inputs"),
        (Session(v8(), shape=(1, 1, 64, 64)), "1 channels"),
        (Session(np.zeros(10, np.float32), meta=NAMES), "Unrecognised output shape"),
    ],
)
def test_unsupported_files_are_refused(model, session, message):
    with pytest.raises(ValueError, match=message):
        model(session)


@pytest.mark.parametrize("kwargs", [{"trust": True}, {"fixed_size": True}, {"dtype": "fp16"}])
def test_options_that_do_not_apply(model, kwargs):
    with pytest.raises(ValueError, match="don't apply"):
        model(Session(v8(), meta=NAMES), **kwargs)


def test_variable_size_is_rounded_before_the_trial_run(model):
    session = Session(v8(), shape=("batch", 3, "h", "w"), meta=NAMES)
    with pytest.warns(UserWarning, match="using 640"):
        det = model(session, size=630)
    assert det.pre.size == 640


def test_yolov5_one_class_at_96px(model):
    # 3 anchors on 12x12 + 6x6 + 3x3 grid cells is 567 rows, the YOLOv5 head at this size
    out = np.zeros((567, 6), dtype=np.float32)
    out[0] = (48.0, 48.0, 48.0, 24.0, 0.9, 1.0)  # cx, cy, w, h, objectness, class score
    det = model(Session(out, shape=(1, 3, 96, 96)), class_names=["drone"])(IMAGE)
    assert det.labels() == ["drone"]
    np.testing.assert_allclose(det.xyxy, [BOX_IMAGE], atol=1e-4)
    np.testing.assert_allclose(det.scores, [0.9], atol=1e-6)
    assert model(Session(out, shape=(1, 3, 96, 96))).class_names == ["0"]


def test_one_class_end_to_end_at_96px_is_not_yolov5(model):
    out = np.zeros((300, 6), dtype=np.float32)
    out[0] = (24.0, 36.0, 72.0, 60.0, 0.9, 0.0)  # x1, y1, x2, y2, score, class
    det = model(Session(out, shape=(1, 3, 96, 96)), class_names=["drone"])(IMAGE)
    assert det.labels() == ["drone"]
    np.testing.assert_allclose(det.xyxy, [BOX_IMAGE], atol=1e-4)
