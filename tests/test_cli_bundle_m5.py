"""Tests for M5 Task 4: odii.load(bundle/), odii export/serve CLI, and pyproject extras."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import odii
from odii import cli, registry
from odii.pipeline import Pipeline
from odii.post.filters import ClassFilter
from odii.pre.hooks import CLAHE
from odii.pre.quality import InputQualityGate
from odii.runtime import bundle as bundle_mod

serve_mod = importlib.import_module("odii.runtime.serve")


class _MockSession:
    def __init__(self, output: np.ndarray):
        self._output = output

    def get_inputs(self):
        return [SimpleNamespace(name="images", shape=[1, 3, 64, 64])]

    def get_outputs(self):
        return [SimpleNamespace(name="output", shape=list(self._output.shape))]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, output_names, feed):
        return [self._output]


def _make_bundle(tmp_path: Path, *, name: str = "yolov7-tiny") -> Path:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    (bundle_dir / "model.onnx").write_bytes(b"fake-onnx")
    manifest = {
        "schema_version": 1,
        "model_name": name,
        "onnx_filename": "model.onnx",
        "onnx_sha256": "deadbeef",
        "model": {
            "input_format": "rgb_float01_nchw",
            "output_format": "yolo_xywh_obj_cls",
            "num_classes": 2,
        },
        "pre": {
            "type": "Letterbox",
            "size": 64,
            "stride": 32,
            "pad_value": 114,
        },
        "post": {
            "type": "YoloNMS",
            "agnostic": True,
            "round_boxes": False,
            "merger": "nms",
        },
        "pre_hooks": [],
        "quality_gate": None,
        "post_filters": [],
        "classes": None,
        "exclude_classes": None,
        "conf": 0.4,
        "iou": 0.5,
        "class_names": ["cat", "dog"],
        "partial": False,
        "omitted_hooks": [],
    }
    (bundle_dir / "odii.json").write_text(json.dumps(manifest), encoding="utf-8")
    return bundle_dir


def test_odii_load_bundle_delegates_without_registry(tmp_path, monkeypatch):
    bundle_dir = _make_bundle(tmp_path)
    out = np.zeros((1, 1, 7), dtype=np.float32)
    sess = _MockSession(out)

    def _fail_resolve(_name):
        raise AssertionError("registry.resolve should not be called for bundle directories")

    monkeypatch.setattr(registry, "resolve", _fail_resolve)

    det = odii.load(
        str(bundle_dir),
        providers=["CPUExecutionProvider"],
        provenance=True,
        _session=sess,
    )
    assert isinstance(det, Pipeline)
    assert det.provenance is True
    assert det.model_name == "yolov7-tiny"
    assert det.weights_sha256 == "deadbeef"
    assert det.class_names == ["cat", "dog"]


def test_odii_load_bundle_applies_explicit_m2_overrides(tmp_path):
    bundle_dir = _make_bundle(tmp_path)
    out = np.zeros((1, 1, 7), dtype=np.float32)
    sess = _MockSession(out)

    hook = CLAHE()
    gate = InputQualityGate(min_std=5.0)
    flt = ClassFilter(classes=["cat"])

    det = odii.load(
        bundle_dir,
        _session=sess,
        pre_hooks=[hook],
        quality_gate=gate,
        classes=["cat"],
        exclude_classes=["dog"],
        post_filters=[flt],
    )
    assert list(det.pre_hooks.hooks) == [hook]
    assert det.quality_gate is gate
    assert det.classes == ["cat"]
    assert det.exclude_classes == ["dog"]
    assert det.post_filters == (flt,)


def test_odii_load_bundle_does_not_import_torch(tmp_path):
    bundle_dir = _make_bundle(tmp_path)
    script = f"""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import odii

class FakeSession:
    def get_inputs(self):
        return [SimpleNamespace(name="images", shape=[1, 3, 64, 64])]
    def get_outputs(self):
        return [SimpleNamespace(name="output", shape=[1, 1, 7])]
    def get_providers(self):
        return ["CPUExecutionProvider"]
    def run(self, output_names, feed):
        return [np.zeros((1, 1, 7), dtype=np.float32)]

det = odii.load(Path({str(bundle_dir)!r}), _session=FakeSession())
assert det.class_names == ["cat", "dog"]
assert "torch" not in sys.modules, "torch should not be imported when loading a bundle"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


def test_odii_load_bundle_forwards_to_load_bundle(tmp_path, monkeypatch):
    bundle_dir = _make_bundle(tmp_path)
    captured = {}
    sentinel = object()

    def _fake_load_bundle(path, *, providers=None, provenance=False, _session=None):
        captured["path"] = path
        captured["providers"] = providers
        captured["provenance"] = provenance
        captured["_session"] = _session
        return sentinel

    monkeypatch.setattr(bundle_mod, "load_bundle", _fake_load_bundle)

    res = odii.load(bundle_dir, providers=["CPUExecutionProvider"], provenance=True)
    assert res is sentinel
    assert captured == {
        "path": bundle_dir,
        "providers": ["CPUExecutionProvider"],
        "provenance": True,
        "_session": None,
    }


def test_build_parser_export_all_flags():
    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "export",
            "yolov7-tiny",
            "--weights",
            "w.pt",
            "--out",
            "out_bundle",
            "--config",
            "a.cfg",
            "--exp",
            "e.py",
            "--names",
            "coco.names",
            "--opset",
            "18",
            "--fixed-size",
            "--force-fixed-size",
            "--no-verify",
            "--allow-partial",
            "--half",
            "--device",
            "cpu",
        ]
    )
    assert args.cmd == "export"
    assert args.model == "yolov7-tiny"
    assert args.weights == "w.pt"
    assert args.out == "out_bundle"
    assert args.config == "a.cfg"
    assert args.exp == "e.py"
    assert args.names == "coco.names"
    assert args.opset == 18
    assert args.fixed_size is True
    assert args.force_fixed_size is True
    assert args.no_verify is True
    assert args.allow_partial is True
    assert args.half is True
    assert args.device == "cpu"


def test_build_parser_export_defaults():
    args = cli.build_parser().parse_args(["export", "yolov7", "--weights", "w.pt", "--out", "b"])
    assert args.opset == 17
    assert args.fixed_size is False
    assert args.force_fixed_size is False
    assert args.no_verify is False
    assert args.allow_partial is False
    assert args.half is False
    assert args.device == "auto"


def test_build_parser_serve_all_flags():
    args = cli.build_parser().parse_args(
        [
            "serve",
            "bundle_dir",
            "--weights",
            "w.pt",
            "--config",
            "a.cfg",
            "--exp",
            "e.py",
            "--names",
            "coco.names",
            "--host",
            "127.0.0.1",
            "--port",
            "9000",
            "--max-concurrency",
            "8",
            "--no-warmup",
            "--device",
            "cuda:0",
        ]
    )
    assert args.cmd == "serve"
    assert args.model == "bundle_dir"
    assert args.weights == "w.pt"
    assert args.config == "a.cfg"
    assert args.exp == "e.py"
    assert args.names == "coco.names"
    assert args.host == "127.0.0.1"
    assert args.port == 9000
    assert args.max_concurrency == 8
    assert args.no_warmup is True
    assert args.device == "cuda:0"


def test_build_parser_serve_defaults():
    args = cli.build_parser().parse_args(["serve", "bundle_dir"])
    assert args.host == "127.0.0.1"
    assert args.port == 8080
    assert args.max_concurrency == 4
    assert args.no_warmup is False
    assert args.device == "auto"
    assert args.weights is None


def test_cli_export_calls_load_and_export(tmp_path, monkeypatch, capsys):
    calls = {}
    fake_det = object()

    def _fake_load(model, **kwargs):
        calls["load_model"] = model
        calls["load_kwargs"] = kwargs
        return fake_det

    def _fake_export(det, out_dir, **kwargs):
        calls["export_det"] = det
        calls["export_out"] = out_dir
        calls["export_kwargs"] = kwargs
        return Path(out_dir)

    monkeypatch.setattr(odii, "load", _fake_load)
    monkeypatch.setattr(odii, "export", _fake_export)

    out_dir = tmp_path / "exported"
    rc = cli.main(
        [
            "export",
            "yolov7-tiny",
            "--weights",
            "w.pt",
            "--out",
            str(out_dir),
            "--opset",
            "17",
            "--fixed-size",
            "--force-fixed-size",
            "--no-verify",
            "--allow-partial",
            "--half",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    assert calls["load_model"] == "yolov7-tiny"
    assert calls["load_kwargs"]["weights"] == "w.pt"
    assert calls["load_kwargs"]["fixed_size"] is True
    assert calls["load_kwargs"]["device"] == "cpu"
    assert calls["export_det"] is fake_det
    assert calls["export_out"] == str(out_dir)
    assert calls["export_kwargs"]["opset"] == 17
    assert calls["export_kwargs"]["verify"] is False
    assert calls["export_kwargs"]["force_fixed_size"] is True
    assert calls["export_kwargs"]["allow_partial"] is True
    assert calls["export_kwargs"]["half"] is True
    assert str(out_dir) in capsys.readouterr().out


@pytest.mark.parametrize(
    "exc",
    [
        KeyError("unknown-model"),
        FileNotFoundError("missing weights"),
        ValueError("bad config"),
        ImportError("onnx not installed"),
    ],
)
def test_cli_export_error_handling(exc, monkeypatch, capsys):
    def _boom(*args, **kwargs):
        raise exc

    monkeypatch.setattr(odii, "load", _boom)
    rc = cli.main(["export", "bad", "--weights", "w.pt", "--out", "out"])
    assert rc == 2
    assert "error:" in capsys.readouterr().err


def test_cli_serve_bundle_and_model(tmp_path, monkeypatch):
    bundle_dir = _make_bundle(tmp_path)
    calls = []
    sentinel = object()

    monkeypatch.setattr(
        odii,
        "load",
        lambda model, **kwargs: (calls.append(("load", model, kwargs)) or sentinel),
    )
    monkeypatch.setattr(
        serve_mod,
        "serve",
        lambda det, **kwargs: calls.append(("serve", det, kwargs)),
    )

    rc = cli.main(
        [
            "serve",
            str(bundle_dir),
            "--host",
            "127.0.0.1",
            "--port",
            "9123",
            "--max-concurrency",
            "2",
            "--no-warmup",
        ]
    )
    assert rc == 0
    assert calls[0] == ("load", str(bundle_dir), {})
    assert calls[1] == (
        "serve",
        sentinel,
        {
            "host": "127.0.0.1",
            "port": 9123,
            "max_concurrency": 2,
            "warmup": False,
            "info": {
                "model_name": "yolov7-tiny",
                "onnx_sha256": "deadbeef",
                "partial": False,
            },
        },
    )

    calls.clear()
    rc = cli.main(["serve", "yolov7-tiny", "--weights", "w.pt", "--device", "cpu"])
    assert rc == 0
    assert calls[0] == (
        "load",
        "yolov7-tiny",
        {"weights": "w.pt", "device": "cpu", "class_names": None},
    )
    assert calls[1] == (
        "serve",
        sentinel,
        {"host": "127.0.0.1", "port": 8080, "max_concurrency": 4, "warmup": True, "info": None},
    )


def test_cli_models_and_predict_intact(capsys):
    rc = cli.main(["models"])
    assert rc == 0
    assert "yolov7" in capsys.readouterr().out

    rc = cli.main(["predict", "nonexistent-model", "missing.jpg", "--weights", "missing.pt"])
    assert rc == 2
    assert "error:" in capsys.readouterr().err


def test_pyproject_extras_and_core_torch():
    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    text = pyproject_path.read_text(encoding="utf-8")

    try:
        import tomllib  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        assert '"torch>=2.1"' in text
        assert '"torchvision>=0.16"' in text
        assert 'onnx = ["onnxruntime>=1.16"]' in text
        assert 'export = ["onnx>=1.15", "onnxruntime>=1.16"]' in text
        assert "serve = []" in text
    else:
        data = tomllib.loads(text)
        deps = data["project"]["dependencies"]
        extras = data["project"]["optional-dependencies"]

        assert "torch>=2.1" in deps
        assert "torchvision>=0.16" in deps
        assert extras["onnx"] == ["onnxruntime>=1.16"]
        assert extras["export"] == ["onnx>=1.15", "onnxruntime>=1.16"]
        assert extras["serve"] == []
