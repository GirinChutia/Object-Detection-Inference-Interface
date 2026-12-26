import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import odii
from odii import Detections, Pipeline, registry
from odii.device import resolve_device
from odii.post import YoloNMS
from odii.pre import Letterbox
from odii.stages import Postprocessor, PreprocessMeta, Preprocessor
from odii.weights import check_weights_path, module_aliases


# ---------- Detections ----------
def _dets():
    return Detections([[0, 0, 10, 10], [5, 5, 20, 20]], [0.9, 0.3], [0, 99], ["a", "b"])


def test_detections_basics():
    d = _dets()
    assert len(d) == 2 and d.xyxy.dtype == np.float32
    sub = d[d.scores > 0.5]
    assert len(sub) == 1 and sub.class_ids[0] == 0
    assert d.labels() == ["a", "class_99"]
    assert d.to_dict()["scores"][0] == pytest.approx(0.9)
    import json
    json.dumps(d.to_dict())


def test_detections_length_mismatch():
    with pytest.raises(ValueError):
        Detections([[0, 0, 1, 1]], [0.5, 0.2], [0])


def test_plot_save(tmp_path):
    img = np.zeros((40, 40, 3), np.uint8)
    out = _dets().plot(img)
    assert out.shape == img.shape and out.any() and not img.any()
    _dets().save(img, str(tmp_path / "o.jpg"))
    assert (tmp_path / "o.jpg").exists()


def test_to_supervision_missing_or_ok():
    try:
        import supervision  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError):
            _dets().to_supervision()
    else:
        assert len(_dets().to_supervision()) == 2


# ---------- lazy import ----------
def test_import_odii_does_not_import_torch():
    code = "import sys, odii; sys.exit(int('torch' in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


# ---------- device ----------
def test_device():
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in ("cuda", "mps", "cpu")
    with pytest.raises(ValueError):
        resolve_device("notadevice")


# ---------- letterbox / postprocess round trip ----------
def test_letterbox_roundtrip():
    img = np.full((100, 200, 3), 50, np.uint8)  # non-square
    x, meta = Letterbox(size=640)(img, torch.device("cpu"))
    assert x.shape == (1, 3, 640, 640) and meta.orig_size == (100, 200)
    # a box at original (20,10)-(120,60) in input coords
    r, (px, py) = meta.ratio[0], meta.pad
    x1, y1, x2, y2 = 20 * r + px, 10 * r + py, 120 * r + px, 60 * r + py
    raw = torch.zeros(1, 1, 6)
    raw[0, 0] = torch.tensor([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, 0.9, 1.0])
    d = YoloNMS()(raw, meta, 0.5, 0.45)
    assert len(d) == 1
    np.testing.assert_allclose(d.xyxy[0], [20, 10, 120, 60], atol=1e-3)


# ---------- user model through Pipeline ----------
class Tiny(torch.nn.Module):
    """Emits one fixed detection per image in the batch."""

    def forward(self, x):
        b = x.shape[0]
        out = torch.zeros(b, 3, 7, device=x.device)
        out[:, 0] = torch.tensor([320, 320, 100, 100, 0.9, 0.8, 0.0], device=x.device)
        out[:, 1] = torch.tensor([320, 320, 98, 98, 0.9, 0.7, 0.0], device=x.device)  # NMS-suppressed
        return out


def _tiny_pipe(**kw):
    return Pipeline(
        Letterbox(640), Tiny(), YoloNMS(), class_names=["x", "y"], device="cpu",
        model_output_format="yolo_xywh_obj_cls", **kw,
    )


def test_pipeline_end_to_end_inputs(tmp_path):
    import cv2
    from PIL import Image

    p = _tiny_pipe()
    img = np.zeros((480, 640, 3), np.uint8)
    d = p(img)
    assert len(d) == 1 and d.labels() == ["x"]
    cv2.imwrite(str(tmp_path / "a.jpg"), img)
    assert len(p(str(tmp_path / "a.jpg"))) == 1
    assert len(p(Image.fromarray(img))) == 1
    assert [len(x) for x in p([img, img])] == [1, 1]


def test_pipeline_errors(tmp_path):
    p = _tiny_pipe()
    with pytest.raises(FileNotFoundError):
        p(str(tmp_path / "nope.jpg"))
    (tmp_path / "bad.jpg").write_text("not an image")
    with pytest.raises(ValueError):
        p(str(tmp_path / "bad.jpg"))
    with pytest.raises(TypeError):
        p(123)


class WrongPost(Postprocessor):
    input_format = "darknet_boxes_confs"


class UntaggedPost(Postprocessor):
    def __call__(self, raw, meta, conf, iou):
        return Detections.empty()


def test_format_check_and_swap():
    with pytest.raises(ValueError, match="darknet_boxes_confs"):
        Pipeline(Letterbox(), Tiny(), WrongPost(), device="cpu", model_output_format="yolo_xywh_obj_cls")
    p = _tiny_pipe()
    with pytest.raises(ValueError):
        p.post = WrongPost()
    assert isinstance(p.post, YoloNMS)  # rolled back
    p.pre = Letterbox(320)  # compatible swap works
    p.post = UntaggedPost()  # untagged skips check
    assert len(p(np.zeros((10, 10, 3), np.uint8))) == 0


def test_custom_preprocessor_subclass():
    class Pre(Preprocessor):
        def __call__(self, image, device):
            return torch.zeros(1, 3, 8, 8), PreprocessMeta(image.shape[:2], (8, 8))

    p = Pipeline(Pre(), Tiny(), UntaggedPost(), device="cpu")
    assert len(p(np.zeros((9, 9, 3), np.uint8))) == 0


# ---------- registry / api ----------
def test_register_load_and_suggestions():
    odii.register("my-tiny", lambda weights=None, device="auto", class_names=None, **kw: _tiny_pipe(),
                  aliases=("my_tiny",), family="test")
    try:
        assert len(odii.load("my-tiny")(np.zeros((20, 20, 3), np.uint8))) == 1
        assert odii.load("my_tiny") is not None
        assert any(m["name"] == "my-tiny" and m["family"] == "test" for m in odii.list_models())
        with pytest.raises(KeyError, match="my-tiny"):
            odii.load("my-tinyy")
    finally:
        registry.unregister("my-tiny")
    with pytest.raises(KeyError):
        odii.load("my_tiny")


def test_entry_point_registration(monkeypatch):
    from importlib import metadata

    class EP:
        name = "ep-tiny"
        def load(self):
            return lambda weights=None, device="auto", class_names=None, **kw: _tiny_pipe()

    monkeypatch.setattr(metadata, "entry_points", lambda group=None: [EP()] if group == "odii.models" else [])
    monkeypatch.setattr(registry, "_entry_points_loaded", False)
    try:
        assert len(odii.load("ep-tiny")(np.zeros((20, 20, 3), np.uint8))) == 1
    finally:
        registry.unregister("ep-tiny")


# ---------- weights ----------
def test_check_weights_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="https://x"):
        check_weights_path(tmp_path / "m.pth", ".pth", "https://x")
    f = tmp_path / "m.bin"
    f.write_text("x")
    with pytest.raises(ValueError, match=r"\.pth"):
        check_weights_path(f, ".pth")
    with pytest.raises(ValueError):
        check_weights_path(None, ".pth")
    g = tmp_path / "m.pth"
    g.write_text("x")
    assert check_weights_path(g, ".pth") == g


def test_module_aliases_restores_sys_modules(tmp_path, monkeypatch):
    pkg = tmp_path / "vend"
    (pkg / "sub").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "sub" / "__init__.py").write_text("")
    (pkg / "sub" / "mod.py").write_text("X = 1")
    monkeypatch.syspath_prepend(str(tmp_path))
    sentinel = type(sys)("utils")  # a pre-existing module that must come back
    monkeypatch.setitem(sys.modules, "utils", sentinel)
    snapshot = set(sys.modules) - {"vend", "vend.sub", "vend.sub.mod"}
    import importlib
    with module_aliases({"models": "vend", "utils": "vend"}):
        m = importlib.import_module("models.sub.mod")
        assert m.X == 1 and sys.modules["utils"] is sys.modules["vend"]
    assert sys.modules["utils"] is sentinel
    assert "models" not in sys.modules and "models.sub.mod" not in sys.modules
    assert not any(k.startswith("models.") for k in sys.modules)
    assert snapshot <= set(sys.modules)


def test_load_sets_conf_and_iou():
    odii.register("my-tiny", lambda weights=None, device="auto", class_names=None: _tiny_pipe())
    try:
        default = odii.load("my-tiny")
        det = odii.load("my-tiny", conf=0.2, iou=0.7)
        assert (det.conf, det.iou) == (0.2, 0.7) != (default.conf, default.iou)
        assert odii.load("my-tiny", conf={"a": 0.3}).conf == {"a": 0.3}
        for bad in ({"conf": 1.5}, {"conf": "0.3"}, {"iou": 45}, {"iou": True}):
            with pytest.raises(ValueError, match=f"{next(iter(bad))} must be"):
                odii.load("my-tiny", **bad)
    finally:
        registry.unregister("my-tiny")
