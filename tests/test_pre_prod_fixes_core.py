"""Regression tests for pre-production fixes across core ODII modules."""

from __future__ import annotations

import importlib
import io
import json
import pickle
import threading
import zipfile
from importlib.resources import files

import numpy as np
import pytest

import odii
from odii import cli
from odii.models import _detr_checkpoints, _peek
from odii.models.identify import ModelFile, _rfdetr, identify
from odii.models.yolo_onnx import _metadata_names
from odii.pipeline import load_coco_names
from odii.pre.hooks import CLAHE

# -- 1. _peek.py ------------------------------------------------------------------------------


def test_peek_supports_rebuild_tensor_v3(tmp_path):
    assert ("torch._utils", "_rebuild_tensor_v3") in _peek._SAFE

    # Craft a minimal pickle that invokes torch._utils._rebuild_tensor_v3 directly.
    payload = (
        b"\x80\x02ctorch._utils\n_rebuild_tensor_v3\n"
        b"(NK\x00K\x03K\x04\x86q\x01K\x04K\x01\x86q\x02\x89NNtR."
    )
    path = tmp_path / "v3.pt"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", payload)

    obj, modules = _peek.peek(path)
    assert isinstance(obj, _peek.TensorShape)
    assert obj.shape == (3, 4)
    assert "torch._utils" in modules


def test_peek_rejects_oversized_zip_header(tmp_path, monkeypatch):
    path = tmp_path / "big_header.pt"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps({"a": "x" * 128}))

    monkeypatch.setattr(_peek, "_MAX_PICKLE_BYTES", 32)
    with pytest.raises(ValueError, match="exceeds"):
        _peek.peek(path)


def test_peek_rejects_zip_stream_overflow_even_with_small_header(tmp_path, monkeypatch):
    raw = pickle.dumps({"a": "x" * 200})
    path = tmp_path / "bomb.pt"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("archive/data.pkl", raw)

    # Simulate a spoofed ZipInfo.file_size smaller than the real decompressed payload.
    real_zip = zipfile.ZipFile

    class _SpoofedInfo:
        def __init__(self, info):
            self._info = info
            self.filename = info.filename
            self.file_size = 1

    class _SpoofedZip:
        def __init__(self, p):
            self._zf = real_zip(p)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self._zf.__exit__(*args)

        def infolist(self):
            return [_SpoofedInfo(z) for z in self._zf.infolist()]

        def open(self, info):
            return self._zf.open(info._info)

    monkeypatch.setattr(_peek.zipfile, "ZipFile", _SpoofedZip)
    monkeypatch.setattr(_peek, "_MAX_PICKLE_BYTES", 64)
    with pytest.raises(ValueError, match="exceeds"):
        _peek.peek(path)


def test_peek_rejects_oversized_legacy_pickle(tmp_path, monkeypatch):
    buf = io.BytesIO()
    pickle.dump(_peek._LEGACY_MAGIC, buf)
    pickle.dump(1001, buf)
    pickle.dump({"system": "linux"}, buf)
    pickle.dump({"blob": "x" * 256}, buf)
    path = tmp_path / "legacy_big.pth"
    path.write_bytes(buf.getvalue())

    monkeypatch.setattr(_peek, "_MAX_PICKLE_BYTES", 64)
    with pytest.raises(ValueError, match="exceeds"):
        _peek.peek(path)


# -- 2. _detr_checkpoints.py ------------------------------------------------------------------


@pytest.mark.parametrize("bad_names", [_peek.Unknown(), "cat", 123, {"a": "cat"}, []])
def test_rfdetr_classes_ignores_non_sequence_or_str(bad_names):
    ids, names = _detr_checkpoints._rfdetr_classes(4, bad_names)
    assert ids == [0, 1, 2]
    assert names is None

    coco_ids, coco_names = _detr_checkpoints._rfdetr_classes(91, bad_names)
    assert len(coco_ids) == 80
    assert coco_names == load_coco_names()


def test_load_dfine_ignores_non_dict_ema_module(tmp_path, monkeypatch):
    path = tmp_path / "dfine_bad_ema.pth"
    path.write_bytes(b"")

    monkeypatch.setattr(
        _detr_checkpoints,
        "load_checkpoint",
        lambda *_a, **_kw: {"ema": {"module": "not-a-dict"}, "model": {}},
    )
    with pytest.raises(ValueError, match="has no D-FINE state dict"):
        _detr_checkpoints._load_dfine(path, "n", trust=False)

    monkeypatch.setattr(
        _detr_checkpoints,
        "load_checkpoint",
        lambda *_a, **_kw: {"ema": {"module": 42}},
    )
    with pytest.raises(ValueError, match="has no D-FINE state dict"):
        _detr_checkpoints._load_dfine(path, "n", trust=False)


# -- 3. identify.py ---------------------------------------------------------------------------


def _rfdetr_shapes(rows=4, layers=4, pos_shape=(1, 40 * 40 + 1, 384), extra=None):
    shapes = {
        "backbone.0.encoder.encoder.embeddings.position_embeddings": pos_shape,
        "class_embed.weight": (rows, 256),
        **{f"transformer.decoder.layers.{i}.linear1.weight": (1,) for i in range(layers)},
    }
    if extra:
        shapes.update(extra)
    return shapes


def test_identify_folder_keeps_rfdetr_m_for_custom_resolution(tmp_path):
    folder = tmp_path / "rfdetr_custom"
    folder.mkdir()
    doc = json.loads(files("odii").joinpath("data/detr/rfdetr-m.json").read_text(encoding="utf-8"))
    doc["backbone_config"]["image_size"] = 640  # neither m (576) nor l (704)
    doc["id2label"] = {"0": "widget"}
    (folder / "config.json").write_text(json.dumps(doc), encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"")

    info = identify(folder)
    assert info.model == "rfdetr-m"


def test_identify_folder_handles_invalid_num_labels(tmp_path):
    for bad_value in ("not-an-int", None):
        folder = tmp_path / f"bad_{bad_value}"
        folder.mkdir()
        doc = json.loads(files("odii").joinpath("data/detr/dfine-s.json").read_text(encoding="utf-8"))
        doc["id2label"] = {}
        doc["num_labels"] = bad_value
        (folder / "config.json").write_text(json.dumps(doc), encoding="utf-8")
        (folder / "model.safetensors").write_bytes(b"")

        info = identify(folder)
        assert info.problem and "damaged" in info.problem


def test_identify_darknet_groups_1_is_yolov3(tmp_path):
    weights = tmp_path / "custom.weights"
    weights.write_bytes(b"x")

    v3_cfg = tmp_path / "v3.cfg"
    v3_cfg.write_text("[net]\nwidth=416\nheight=416\n[convolutional]\ngroups=1\n[yolo]\nclasses=2\n")
    assert identify(weights, config=v3_cfg).model == "yolov3"

    v4_cfg = tmp_path / "v4.cfg"
    v4_cfg.write_text("[net]\nwidth=416\nheight=416\n[convolutional]\ngroups=2\n[yolo]\nclasses=2\n")
    assert identify(weights, config=v4_cfg).model == "yolov4"


def test_identify_rfdetr_keypoint_and_shape_and_bool_resolution():
    info = ModelFile("kp.pth", "checkpoint")
    assert _rfdetr(info, _rfdetr_shapes(layers=3, extra={"keypoint_head.weight": (1,)}), None, None)
    assert info.problem and "keypoint" in info.problem

    info_empty_mask = ModelFile("det.pth", "checkpoint")
    assert _rfdetr(
        info_empty_mask,
        _rfdetr_shapes(layers=3, extra={"_kp_active_mask": (0, 0)}),
        None,
        None,
    )
    assert info_empty_mask.problem is None
    assert info_empty_mask.model == "rfdetr-s"

    for bad_pos in ((1,), (1, 0, 384), (1, -5, 384)):
        info_pos = ModelFile("bad_pos.pth", "checkpoint")
        assert _rfdetr(info_pos, _rfdetr_shapes(layers=3, pos_shape=bad_pos), None, None)
        assert info_pos.model == "rfdetr-s"
        assert info_pos.input_size is None

    info_bool = ModelFile("bool_res.pth", "checkpoint")
    assert _rfdetr(info_bool, _rfdetr_shapes(layers=3), {"resolution": True}, None)
    assert info_bool.input_size == 40 * 16


# -- 4. yolo_onnx.py --------------------------------------------------------------------------


def test_metadata_names_handles_bare_str_and_numeric_dict_keys():
    assert _metadata_names("'drone'") == ["drone"]
    assert _metadata_names("''") is None
    assert _metadata_names("{'10': 'ten', '2': 'two', '0': 'zero'}") == ["zero", "two", "ten"]
    assert _metadata_names("{'b': 'dog', 'a': 'cat'}") == ["cat", "dog"]


# -- 5. yolox.py ------------------------------------------------------------------------------


def test_yolox_build_rejects_truthy_non_dict_model(tmp_path, monkeypatch):
    from odii.models import yolox

    path = tmp_path / "bad_yolox.pth"
    path.write_bytes(b"")
    monkeypatch.setattr(yolox, "load_checkpoint", lambda *_a, **_kw: {"model": 123})
    with pytest.raises(ValueError, match="not a YOLOX checkpoint"):
        yolox.build("s", weights=path)


# -- 6. cli.py --------------------------------------------------------------------------------


def test_cli_serve_forwards_load_options_and_handles_oserror(tmp_path, monkeypatch, capsys):
    serve_mod = importlib.import_module("odii.runtime.serve")
    calls = []
    sentinel = object()

    monkeypatch.setattr(
        odii,
        "load",
        lambda model, **kwargs: (calls.append((model, kwargs)) or sentinel),
    )
    monkeypatch.setattr(serve_mod, "serve", lambda *_a, **_kw: None)

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "odii.json").write_text(json.dumps({"model_name": "m"}), encoding="utf-8")

    rc = cli.main(
        [
            "serve",
            str(bundle),
            "--device",
            "cpu",
            "--names",
            "cat,dog",
            "--size",
            "64",
            "--config",
            "c.cfg",
            "--exp",
            "e.py",
            "--trust",
        ]
    )
    assert rc == 0
    assert calls == [
        (
            str(bundle),
            {
                "config": "c.cfg",
                "exp": "e.py",
                "size": 64,
                "trust": True,
                "device": "cpu",
                "class_names": ["cat", "dog"],
            },
        )
    ]

    calls.clear()
    rc = cli.main(
        [
            "serve",
            "yolov7",
            "--weights",
            "w.pt",
            "--device",
            "cpu",
            "--names",
            "cat,dog",
            "--size",
            "320",
            "--config",
            "c.cfg",
            "--exp",
            "e.py",
            "--trust",
        ]
    )
    assert rc == 0
    assert calls == [
        (
            "yolov7",
            {
                "weights": "w.pt",
                "device": "cpu",
                "class_names": ["cat", "dog"],
                "config": "c.cfg",
                "exp": "e.py",
                "size": 320,
                "trust": True,
            },
        )
    ]

    def _boom(*_a, **_kw):
        raise OSError("address already in use")

    monkeypatch.setattr(serve_mod, "serve", _boom)
    rc = cli.main(["serve", "yolov7", "--weights", "w.pt"])
    assert rc == 2
    assert "error:" in capsys.readouterr().err


# -- 7. pre/hooks.py --------------------------------------------------------------------------


def test_clahe_uses_thread_local_instances_and_pickles():
    clahe = CLAHE(clip_limit=3.0, tile_grid_size=(4, 4))
    main_first = clahe._get_clahe()
    main_second = clahe._get_clahe()
    assert main_first is main_second

    worker_instances = []

    def _worker():
        img = np.linspace(0, 255, 64 * 64, dtype=np.uint8).reshape(64, 64)
        out = clahe(img)
        assert out.shape == (64, 64, 3)
        worker_instances.append(clahe._get_clahe())

    t = threading.Thread(target=_worker)
    t.start()
    t.join()
    assert len(worker_instances) == 1
    assert worker_instances[0] is not main_first

    restored = pickle.loads(pickle.dumps(clahe))
    assert restored.clip_limit == 3.0
    assert restored.tile_grid_size == (4, 4)
    img = np.zeros((32, 32), dtype=np.uint8)
    assert restored(img).shape == (32, 32, 3)
