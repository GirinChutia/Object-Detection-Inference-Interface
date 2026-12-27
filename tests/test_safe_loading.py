"""Checkpoints load in PyTorch's safe mode. Pickled checkpoints need trust=True."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

import torch

import odii
from odii import cli, registry
from odii.weights import load_checkpoint

IMG = Path(__file__).parent / "images" / "test_image.jpg"


class _Evil:
    """Pickles as a call to open(marker, "w"), so loading it creates the marker file."""

    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return (open, (self.marker, "w"))


def _evil(tmp_path, filename, marker):
    path = tmp_path / filename
    torch.save({"model": _Evil(marker)}, path)
    return path


# load_checkpoint ------------------------------------------------------------------


def test_pickled_checkpoint_is_refused_by_default(tmp_path):
    marker = tmp_path / "marker.txt"
    path = _evil(tmp_path, "evil.pt", marker)
    with pytest.raises(ValueError, match="trust=True") as info:
        load_checkpoint(path)
    assert "evil.pt" in str(info.value)
    assert "--trust" in str(info.value)
    assert isinstance(info.value.__cause__, pickle.UnpicklingError)
    assert not marker.exists()


def test_trust_runs_the_pickled_code(tmp_path):
    marker = tmp_path / "marker.txt"
    path = _evil(tmp_path, "evil.pt", marker)
    ckpt = load_checkpoint(path, trust=True)
    ckpt["model"].close()
    assert marker.exists()


def test_plain_state_dict_loads_in_safe_mode(tmp_path):
    path = tmp_path / "plain.pth"
    torch.save(torch.nn.Linear(2, 3).state_dict(), path)
    state = load_checkpoint(path)
    assert set(state) == {"weight", "bias"}


# odii.load -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, filename",
    [
        ("yolox-s", "evil.pth"),
    ],
)
def test_odii_load_refuses_pickled_checkpoint_by_default(tmp_path, name, filename):
    marker = tmp_path / "marker.txt"
    path = _evil(tmp_path, filename, marker)
    with pytest.raises(ValueError, match="trust=True"):
        odii.load(name, weights=path, device="cpu")
    assert not marker.exists()


@pytest.mark.parametrize("name", ["yolov7", "yolov9-t"])
def test_mit_yolo_loaders_reject_pickled_files_without_running_them(tmp_path, name):
    marker = tmp_path / "marker.txt"
    path = _evil(tmp_path, "evil.pt", marker)
    with pytest.raises(ValueError, match="MultimediaTechLab"):
        odii.load(name, weights=path, device="cpu")
    assert not marker.exists()


@pytest.fixture
def factories():
    seen = []

    def plain(weights=None, device="auto", class_names=None):
        seen.append({"weights": weights})
        return "plain-pipeline"

    def with_trust(weights=None, device="auto", class_names=None, trust=False):
        seen.append({"trust": trust})
        return "trust-pipeline"

    registry.register("test-plain-factory", plain)
    registry.register("test-trust-factory", with_trust)
    yield seen
    registry.unregister("test-plain-factory")
    registry.unregister("test-trust-factory")


def test_factory_without_trust_parameter_works_when_trust_not_passed(factories):
    assert odii.load("test-plain-factory", weights="w.pt", device="cpu") == "plain-pipeline"
    assert factories == [{"weights": "w.pt"}]


def test_trust_is_forwarded_only_when_true(factories):
    odii.load("test-trust-factory", weights="w.pt", device="cpu")
    odii.load("test-trust-factory", weights="w.pt", device="cpu", trust=True)
    assert factories == [{"trust": False}, {"trust": True}]


# CLI -------------------------------------------------------------------------------


def test_cli_predict_refuses_pickled_checkpoint_without_trust(tmp_path, capsys):
    marker = tmp_path / "marker.txt"
    path = _evil(tmp_path, "evil.pth", marker)
    rc = cli.main(["predict", "yolox-s", str(IMG), "--weights", str(path), "--device", "cpu"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "trust=True" in err and "--trust" in err
    assert not marker.exists()


def test_cli_trust_flags_parse():
    parser = cli.build_parser()
    base = ["yolov7", "x.jpg", "--weights", "w.pt"]
    assert parser.parse_args(["predict", *base]).trust is False
    assert parser.parse_args(["predict", *base, "--trust"]).trust is True
    export = ["export", "yolov7", "--weights", "w.pt", "--out", "b"]
    assert parser.parse_args([*export, "--trust"]).trust is True
    assert parser.parse_args(["serve", "yolov7", "--weights", "w.pt", "--trust"]).trust is True
    assert parser.parse_args(["bench", "yolov7", "--weights", "w.pt", "--trust"]).trust is True
    diff = ["diff", "yolov7", "yolox-s", "x.jpg"]
    args = parser.parse_args([*diff, "--baseline-trust", "--candidate-trust"])
    assert (args.baseline_trust, args.candidate_trust) == (True, True)
    args = parser.parse_args(diff)
    assert (args.baseline_trust, args.candidate_trust) == (False, False)


def test_cli_forwards_trust_only_when_given(tmp_path, monkeypatch):
    calls = []

    def fake_load(model, **kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(odii, "load", fake_load)
    monkeypatch.setattr(odii, "export", lambda det, out, **kw: Path(out))
    base = ["export", "yolov7", "--weights", "w.pt", "--out", str(tmp_path / "b"), "--no-verify"]
    assert cli.main(base) == 0
    assert cli.main([*base, "--trust"]) == 0
    assert "trust" not in calls[0]
    assert calls[1]["trust"] is True


# real checkpoints ------------------------------------------------------------------


@pytest.mark.weights
def test_yolox_s_loads_in_safe_mode(weights_dir):
    pipe = odii.load("yolox-s", weights=weights_dir / "yolox_s.pth", device="cpu")
    assert len(pipe(np.zeros((96, 128, 3), np.uint8), conf=0.99)) == 0


def test_old_torch_is_named_instead_of_blaming_the_file(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    weights = tmp_path / "v7.pt"
    weights.write_bytes(b"")
    monkeypatch.delattr(torch.serialization, "safe_globals", raising=False)
    with pytest.raises(ValueError, match="PyTorch 2.5"):
        odii.load("yolov7", weights=weights)
