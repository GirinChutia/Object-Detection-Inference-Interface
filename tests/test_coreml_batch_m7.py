"""CoreML session options: batch splitting, model format per family, compile cache, fallbacks.

Most tests use a fake onnxruntime module, so they run on Linux CI without CoreML. The tiny
real-model test needs onnx and onnxruntime and is skipped when they are missing.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import odii
from odii import Pipeline
from odii.post import YoloNMS
from odii.pre import Letterbox
from odii.runtime.bundle import load_bundle
from odii.runtime.onnx import OnnxStage, coreml_available
from odii.stages import ModelStage

COREML = "CoreMLExecutionProvider"
CPU = "CPUExecutionProvider"


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path, monkeypatch):
    """Keep every cache write under tmp_path, never the real ~/.cache."""
    monkeypatch.setenv("ODII_CACHE_DIR", str(tmp_path / "odii-cache"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


def _name(provider) -> str:
    return provider[0] if isinstance(provider, tuple) else provider


def _fake_ort(
    *,
    version: str = "1.23.2",
    available=(COREML, CPU),
    fail_coreml_create: bool = False,
    fail_coreml_run: bool = False,
):
    class SessionOptions:
        def __init__(self):
            self.overrides: dict[str, int] = {}

        def add_free_dimension_override_by_name(self, name, value):
            self.overrides[name] = value

    class Session:
        def __init__(self, path, sess_options=None, providers=None):
            self.path = path
            self.sess_options = sess_options
            self.providers = list(providers)
            self.runs: list[int] = []
            if fail_coreml_create and _name(self.providers[0]) == COREML:
                raise RuntimeError("CoreML could not compile this graph")

        def get_inputs(self):
            return [SimpleNamespace(name="images", type="tensor(float)")]

        def get_outputs(self):
            return [SimpleNamespace(name="boxes"), SimpleNamespace(name="scores")]

        def run(self, names, feed):
            x = feed["images"]
            self.runs.append(int(x.shape[0]))
            if fail_coreml_run and _name(self.providers[0]) == COREML:
                raise RuntimeError("Error in building plan")
            flat = x.reshape(x.shape[0], -1)
            return [x * 2, flat[:, :4] + 1]

    return SimpleNamespace(
        InferenceSession=Session,
        SessionOptions=SessionOptions,
        get_available_providers=lambda: list(available),
        __version__=version,
    )


def _model(tmp_path, content: bytes = b"model-a"):
    path = tmp_path / "model.onnx"
    path.write_bytes(content)
    return path


def _session_of(obj) -> object:
    """The onnxruntime session of an OnnxStage, or of a Pipeline built from a bundle."""
    stage = obj if isinstance(obj, OnnxStage) else obj.model
    return stage.session


# -- batch splitting -------------------------------------------------------------------


def test_coreml_splits_batch_and_concatenates_outputs(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort())
    stage = OnnxStage(_model(tmp_path), coreml_format="MLProgram")
    x = np.arange(3 * 2 * 2 * 2, dtype=np.float32).reshape(3, 2, 2, 2)

    out = stage(x)

    assert _session_of(stage).runs == [1, 1, 1]
    assert isinstance(out, list) and len(out) == 2
    np.testing.assert_array_equal(out[0], x * 2)
    assert out[1].shape == (3, 4)
    np.testing.assert_array_equal(out[1], x.reshape(3, -1)[:, :4] + 1)


def test_single_image_and_list_input_still_work(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort())
    stage = OnnxStage(_model(tmp_path), coreml_format="NeuralNetwork")
    stage(np.ones((1, 3, 2, 2), np.float32))
    stage([np.ones((3, 2, 2), np.float32), np.ones((3, 2, 2), np.float32)])
    assert _session_of(stage).runs == [1, 1, 1]


def test_coreml_session_gets_batch_override_and_provider_options(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort())
    model = _model(tmp_path)
    stage = OnnxStage(model, coreml_format="MLProgram")
    sess = _session_of(stage)

    assert sess.sess_options.overrides == {"batch": 1}
    name, options = sess.providers[0]
    assert name == COREML
    assert options["ModelFormat"] == "MLProgram"
    assert sess.providers[1] == CPU
    cache = options["ModelCacheDirectory"]
    assert cache.startswith(str(tmp_path / "odii-cache" / "coreml"))


def test_without_format_providers_are_plain_and_batch_runs_whole(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort())
    stage = OnnxStage(_model(tmp_path))
    sess = _session_of(stage)
    assert sess.providers == [COREML, CPU]
    assert sess.sess_options is None
    stage(np.ones((3, 3, 2, 2), np.float32))
    assert sess.runs == [3]


def test_coreml_not_chosen_means_no_splitting(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort())
    stage = OnnxStage(_model(tmp_path), providers=[CPU], coreml_format="MLProgram")
    sess = _session_of(stage)
    assert sess.providers == [CPU] and sess.sess_options is None
    stage(np.ones((3, 3, 2, 2), np.float32))
    assert sess.runs == [3]


def test_old_onnxruntime_skips_coreml_options(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort(version="1.19.2"))
    stage = OnnxStage(_model(tmp_path), coreml_format="MLProgram")
    sess = _session_of(stage)
    assert sess.providers == [COREML, CPU]
    assert sess.sess_options is None
    stage(np.ones((3, 3, 2, 2), np.float32))
    assert sess.runs == [3]


def test_coreml_version_gate():
    assert coreml_available(_fake_ort(version="1.20.0"))
    assert coreml_available(_fake_ort(version="1.23.2rc1"))
    assert not coreml_available(_fake_ort(version="1.19.2"))
    assert not coreml_available(_fake_ort(available=(CPU,)))


def test_user_coreml_tuple_is_left_as_given(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort())
    user = [(COREML, {"ModelCacheDirectory": "/my/cache"}), CPU]
    stage = OnnxStage(_model(tmp_path), providers=user, coreml_format="MLProgram")
    sess = _session_of(stage)
    assert sess.providers == user
    assert sess.sess_options is None
    stage(np.ones((3, 3, 2, 2), np.float32))
    assert sess.runs == [3]


# -- fallbacks ----------------------------------------------------------------------


def test_load_time_fallback_uses_cpu_without_coreml_options(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort(fail_coreml_create=True))
    with pytest.warns(UserWarning, match="could not load"):
        stage = OnnxStage(_model(tmp_path), coreml_format="MLProgram")
    sess = _session_of(stage)
    assert sess.providers == [CPU]
    assert sess.sess_options is None
    stage(np.ones((3, 3, 2, 2), np.float32))
    assert sess.runs == [3]


def test_run_time_fallback_runs_whole_batch_on_cpu(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort(fail_coreml_run=True))
    stage = OnnxStage(_model(tmp_path), coreml_format="MLProgram")
    x = np.ones((3, 3, 2, 2), np.float32)
    with pytest.warns(RuntimeWarning, match="falling back"):
        out = stage(x)
    np.testing.assert_array_equal(out[0], x * 2)
    assert _session_of(stage).providers == [CPU]
    assert _session_of(stage).sess_options is None

    stage(np.ones((2, 3, 2, 2), np.float32))
    assert _session_of(stage).runs == [3, 2]


def test_explicit_coreml_failure_still_raises(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort(fail_coreml_create=True))
    with pytest.raises(RuntimeError, match="could not compile"):
        OnnxStage(_model(tmp_path), providers=[COREML, CPU], coreml_format="MLProgram")


# -- compile cache ------------------------------------------------------------------


def test_cache_key_follows_model_content_version_and_format(tmp_path):
    from odii.runtime.onnx import _coreml_cache_dir

    model = _model(tmp_path, b"one")
    base = _coreml_cache_dir(model, "1.23.2", "MLProgram")
    assert base == _coreml_cache_dir(model, "1.23.2", "MLProgram")
    assert base.parent == tmp_path / "odii-cache" / "coreml"
    assert base.is_dir()

    model.write_bytes(b"two")
    changed_model = _coreml_cache_dir(model, "1.23.2", "MLProgram")
    assert changed_model != base
    assert _coreml_cache_dir(model, "1.24.0", "MLProgram") not in (base, changed_model)
    assert _coreml_cache_dir(model, "1.23.2", "NeuralNetwork") not in (base, changed_model)


def test_cache_root_defaults_to_home_cache(tmp_path, monkeypatch):
    from odii.runtime.onnx import _coreml_cache_dir

    monkeypatch.delenv("ODII_CACHE_DIR", raising=False)
    model = _model(tmp_path)
    cache = _coreml_cache_dir(model, "1.23.2", "MLProgram")
    assert cache.parent == tmp_path / "home" / ".cache" / "odii" / "coreml"


def test_unusable_cache_dir_loads_without_cache(tmp_path, monkeypatch):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("file in the way")
    monkeypatch.setenv("ODII_CACHE_DIR", str(blocker))
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort())

    stage = OnnxStage(_model(tmp_path), coreml_format="MLProgram")
    name, options = _session_of(stage).providers[0]
    assert name == COREML
    assert "ModelCacheDirectory" not in options
    assert options["ModelFormat"] == "MLProgram"


# -- bundles: provider default and format ----------------------------------------------


def _bundle(tmp_path, post="YoloNMS", default_providers=None, name="bundle"):
    root = tmp_path / name
    root.mkdir()
    input_format, output_format = {
        "YoloNMS": ("rgb_float01_nchw", "yolo_xywh_obj_cls"),
        "YoloxPostprocessor": ("rgb_float01_nchw", "yolox_decoded_xywh_obj_cls"),
        "DetrPostprocessor": ("rgb_float01_nchw", "detr_logits_cxcywh"),
    }[post]
    (root / "model.onnx").write_bytes(b"bundle-model")
    manifest = {
        "schema_version": 1,
        "model_name": None,
        "onnx_filename": "model.onnx",
        "model": {
            "input_format": input_format,
            "output_format": output_format,
            "num_classes": 1,
        },
        "pre": {"type": "Letterbox", "size": 32},
        "post": {"type": post, "num_classes": 1},
        "pre_hooks": [],
        "quality_gate": None,
        "post_filters": [],
        "classes": None,
        "exclude_classes": None,
        "conf": 0.5,
        "iou": 0.45,
        "class_names": ["a"],
        "partial": False,
        "omitted_hooks": [],
    }
    if default_providers is not None:
        manifest["default_providers"] = default_providers
    (root / "odii.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


@pytest.mark.parametrize(
    "post, expected",
    [
        ("YoloxPostprocessor", "MLProgram"),
        ("DetrPostprocessor", "MLProgram"),
        ("YoloNMS", "NeuralNetwork"),
    ],
)
def test_coreml_format_follows_the_postprocessor(tmp_path, monkeypatch, post, expected):
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort())
    sess = _session_of(load_bundle(_bundle(tmp_path, post)))
    name, options = sess.providers[0]
    assert name == COREML and options["ModelFormat"] == expected
    assert sess.sess_options.overrides == {"batch": 1}
    assert ("ModelCacheDirectory" in options) == (expected == "MLProgram")


@pytest.mark.parametrize(
    "post, expect_coreml", [("DetrPostprocessor", True), ("YoloNMS", False)]
)
def test_cpu_default_is_ignored_only_for_detr(tmp_path, monkeypatch, post, expect_coreml):
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort())
    root = _bundle(tmp_path, post, default_providers=[CPU])

    sess = _session_of(load_bundle(root))

    if expect_coreml:
        assert sess.providers[0][0] == COREML
    else:
        assert sess.providers == [CPU]
        assert sess.sess_options is None


def test_private_cache_switch_loads_without_a_cache(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort())
    sess = _session_of(load_bundle(_bundle(tmp_path, "YoloxPostprocessor"), _coreml_cache=False))
    assert "ModelCacheDirectory" not in sess.providers[0][1]
    assert not (tmp_path / "odii-cache").exists()


def test_cpu_default_kept_for_old_onnxruntime_and_without_coreml(tmp_path, monkeypatch):
    root = _bundle(tmp_path, "DetrPostprocessor", default_providers=[CPU])

    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort(version="1.19.2"))
    assert _session_of(load_bundle(root)).providers == [CPU]

    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort(available=(CPU,)))
    assert _session_of(load_bundle(root)).providers == [CPU]


def test_explicit_providers_and_device_cpu_still_give_cpu(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort())
    root = _bundle(tmp_path, "DetrPostprocessor", default_providers=[CPU])

    assert _session_of(load_bundle(root, providers=[CPU])).providers == [CPU]

    loaded = odii.load(root, device="cpu")
    assert _session_of(loaded.model).providers == [CPU]

    auto = odii.load(root)
    assert _session_of(auto.model).providers[0][0] == COREML


def test_bundle_without_default_providers_uses_auto_choice(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort())
    root = _bundle(tmp_path, "YoloxPostprocessor")
    sess = _session_of(load_bundle(root))
    assert sess.providers[0][0] == COREML
    assert sess.providers[0][1]["ModelFormat"] == "MLProgram"


# -- export verification ---------------------------------------------------------------


class _ExportSession:
    def get_inputs(self):
        return [SimpleNamespace(name="images", type="tensor(float)")]

    def get_outputs(self):
        return [SimpleNamespace(name="output")]

    def run(self, names, feed):
        out = np.zeros((len(feed["images"]), 1, 6), np.float32)
        out[:, 0] = [16, 16, 8, 8, 0.9, 1.0]
        return [out]


class _ExportModel(ModelStage):
    is_torch = False

    def __init__(self):
        super().__init__(input_format="rgb_float01_nchw", output_format="yolo_xywh_obj_cls")

    def to(self, device):
        return self

    def __call__(self, x):
        return _ExportSession().run(None, {"images": x})[0]


def test_export_batch_check_runs_on_cpu_session(tmp_path, monkeypatch):
    export_mod = importlib.import_module("odii.runtime.export")
    pipe = Pipeline(Letterbox(32), _ExportModel(), YoloNMS(), class_names=["a"])
    loads: list[object] = []
    real_load = export_mod.load_bundle

    def spy_load(path, **kwargs):
        loads.append(kwargs.get("providers"))
        return real_load(path, **kwargs)

    checked: list[object] = []

    def spy_batch(torch_pipe, onnx_pipe, images):
        checked.append(loads[-1])

    monkeypatch.setattr(export_mod, "load_bundle", spy_load)
    monkeypatch.setattr(export_mod, "_is_detr", lambda p: True)
    monkeypatch.setattr(export_mod, "_verify_batch", spy_batch)

    def write_onnx(pipe, path, **kwargs):
        path.write_bytes(b"exported")

    out = odii.export(
        pipe,
        tmp_path / "bundle",
        _onnx_exporter=write_onnx,
        _verify_session=_ExportSession(),
        verify_images=[np.full((64, 64, 3), 128, np.uint8)],
    )
    assert (out / "model.onnx").is_file()
    assert loads == [None, ["CPUExecutionProvider"]]
    assert checked == [["CPUExecutionProvider"]]


# -- real onnxruntime and a tiny generated model ----------------------------------------


def _tiny_model(path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, ["batch", 3, 2, 2])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, ["batch", 3, 2, 2])
    two = helper.make_tensor("two", TensorProto.FLOAT, [], [2.0])
    node = helper.make_node("Mul", ["images", "two"], ["out"])
    graph = helper.make_graph([node], "tiny", [inp], [out], initializer=[two])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(path))
    return path


def test_real_tiny_model_batches_on_cpu(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    path = _tiny_model(tmp_path / "tiny.onnx")
    x = np.arange(3 * 3 * 2 * 2, dtype=np.float32).reshape(3, 3, 2, 2)

    # CoreML is not in the providers here, so the stage runs the whole batch in one call
    stage = OnnxStage(path, providers=["CPUExecutionProvider"], coreml_format="MLProgram")
    np.testing.assert_array_equal(stage(x), x * 2)

    stage_auto = OnnxStage(path, coreml_format="NeuralNetwork")
    np.testing.assert_array_equal(stage_auto(x), x * 2)


def test_real_onnxruntime_fixed_batch_override_api(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    if tuple(int(n) for n in ort.__version__.split(".")[:2]) < (1, 20):
        pytest.skip("batch override needs onnxruntime 1.20")
    path = _tiny_model(tmp_path / "tiny.onnx")
    so = ort.SessionOptions()
    so.add_free_dimension_override_by_name("batch", 1)
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    one = np.ones((1, 3, 2, 2), np.float32)
    np.testing.assert_array_equal(sess.run(None, {"images": one})[0], one * 2)


def test_stage_module_stays_torch_free():
    code = (
        "import sys\n"
        "import odii.runtime.onnx, odii.runtime.bundle\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("post, expected", [("YoloxPostprocessor", "NeuralNetwork"),
                                            ("DetrPostprocessor", "MLProgram")])
def test_large_yolox_files_stay_neural_network(tmp_path, monkeypatch, post, expected):
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort())
    monkeypatch.setattr("odii.runtime.bundle._COREML_YOLOX_MLPROGRAM_MAX_BYTES", 4)
    sess = _session_of(load_bundle(_bundle(tmp_path, post)))
    assert sess.providers[0][1]["ModelFormat"] == expected


@pytest.mark.parametrize("min_bytes, expect_coreml", [(4, True), (1000, False)])
def test_half_rfdetr_keeps_the_cpu_default(tmp_path, monkeypatch, min_bytes, expect_coreml):
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort())
    monkeypatch.setattr("odii.runtime.bundle._RFDETR_FP32_MIN_BYTES", min_bytes)
    root = _bundle(tmp_path, "DetrPostprocessor", default_providers=["CPUExecutionProvider"])
    manifest = json.loads((root / "odii.json").read_text())
    manifest["model"]["input_format"] = "detr_rgb_imagenet_nchw"
    manifest["pre"] = {"type": "DetrPreprocessor", "size": [32, 32], "normalize": True,
                       "resize": "linear"}
    (root / "odii.json").write_text(json.dumps(manifest))
    sess = _session_of(load_bundle(root))
    first = sess.providers[0]
    assert (first != CPU and first[0] == COREML) == expect_coreml
