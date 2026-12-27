import re
from importlib.resources import files

import pytest

pytest.importorskip("torch")

import odii


def _dummy(tmp_path, name):
    p = tmp_path / name
    p.write_bytes(b"\0" * 16)
    return p


@pytest.mark.parametrize("model,ext", [("yolov3", ".weights"), ("yolov4", ".weights")])
def test_class_names_mismatch_raises_before_weights_are_read(tmp_path, model, ext):
    w = _dummy(tmp_path, "w" + ext)
    with pytest.raises(ValueError, match="80 classes"):
        odii.load(model, weights=w, class_names=["a", "b"])


def test_missing_config(tmp_path):
    with pytest.raises(FileNotFoundError):
        odii.load("yolov3", weights=_dummy(tmp_path, "w.weights"), config=tmp_path / "nope.cfg")


def test_custom_cfg_class_count_is_read_from_cfg(tmp_path):
    """3-class yolov3 cfg: the three conv layers before [yolo] need (3+5)*3=24 filters."""
    txt = files("odii").joinpath("data/cfg/yolov3.cfg").read_text()
    txt = txt.replace("classes=80", "classes=3")
    txt = re.sub(r"filters=255", "filters=24", txt)
    cfg = tmp_path / "three.cfg"
    cfg.write_text(txt)
    w = _dummy(tmp_path, "w.weights")
    with pytest.raises(ValueError, match="3 classes"):
        odii.load("yolov3", weights=w, config=cfg, class_names=["a", "b"])
    # class_names omitted -> class_0.. fallback with a warning (then fails reading the dummy weights)
    with pytest.warns(UserWarning, match="class_0"), pytest.raises(Exception):  # noqa: B017
        odii.load("yolov3", weights=w, config=cfg)


def test_device_status_listed():
    ms = {m["name"]: m for m in odii.list_models()}
    for name in ("yolox-s", "yolov3", "yolov4", "yolov7", "yolov9-t"):
        assert ms[name]["devices"]["mps"] == "verified"


def test_new_coords_cfg_is_not_passed_through_sigmoid_twice(tmp_path):
    """One 1x1 cell with zero weights: the logistic layer outputs 0.5 everywhere."""
    import numpy as np

    cfg = tmp_path / "tiny.cfg"
    cfg.write_text(
        "[net]\nwidth=32\nheight=32\nchannels=3\n"
        "[convolutional]\nsize=32\nstride=32\nfilters=6\nactivation=logistic\n"
        "[yolo]\nmask=0\nanchors=10,20\nclasses=1\nnum=1\nnew_coords=1\nscale_x_y=2.0\n"
    )
    weights = tmp_path / "tiny.weights"
    header = np.array([0, 2, 0, 0, 0], dtype=np.int32).tobytes()
    weights.write_bytes(header + np.zeros(6 + 6 * 3 * 32 * 32, dtype=np.float32).tobytes())
    det = odii.load("yolov3", weights=weights, config=cfg, class_names=["a"], device="cpu")

    import torch

    row = det._model.module(torch.zeros(1, 3, 32, 32))[0, 0]
    assert row.tolist() == pytest.approx([16, 16, 10, 20, 0.5, 0.5])


@pytest.mark.parametrize("name,file", [
    ("yolov3", "yolov3.weights"), ("yolov4", "yolov4.weights"), ("yolov7", "v7.pt"),
    ("yolov9-t", "v9-t.pt"), ("yolox-s", "yolox_s.pth"),
])
def test_odd_input_size_is_rounded_up(name, file):
    import os
    from pathlib import Path

    import numpy as np

    path = Path(os.environ.get("ODII_WEIGHTS_DIR", "weights")) / file
    if not path.is_file():
        pytest.skip(f"{file} not available")
    det = odii.load(name, weights=path, device="cpu")
    with pytest.warns(UserWarning, match="using 608"):
        det.pre.size = (600, 600) if isinstance(det.pre.size, tuple) else 600
    assert det.pre.size in (608, (608, 608))
    det(np.zeros((480, 640, 3), np.uint8))


def test_yolov4_size_argument_is_used():
    import os
    from pathlib import Path

    path = Path(os.environ.get("ODII_WEIGHTS_DIR", "weights")) / "yolov4.weights"
    if not path.is_file():
        pytest.skip("yolov4.weights not available")
    assert odii.load("yolov4", weights=path, device="cpu", size=416).pre.size == (416, 416)
