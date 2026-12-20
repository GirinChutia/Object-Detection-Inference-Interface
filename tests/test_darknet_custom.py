import re
from importlib.resources import files

import pytest

pytest.importorskip("torch")

import odii  # noqa: E402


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
    with pytest.warns(UserWarning, match="class_0"), pytest.raises(Exception):  # noqa: B017,PT011
        odii.load("yolov3", weights=w, config=cfg)


def test_device_status_listed():
    ms = {m["name"]: m for m in odii.list_models()}
    for name in ("yolox-s", "yolov3", "yolov4", "yolov6", "yolov7"):
        assert ms[name]["devices"]["mps"] == "verified"
