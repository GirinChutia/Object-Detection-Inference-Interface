"""Parity against the M0 baselines.

M1 stage: re-runs the *legacy* implementation (a pristine worktree of the legacy code, in a
legacy Python env with torch 2.1-2.5) and compares with tests/baselines/*.json, proving the
harness and the baselines. From M3 the tests switch to the new API model by model.

  ODII_WEIGHTS_DIR=~/odii-weights \
  ODII_LEGACY_SRC=/path/to/legacy-worktree/src \
  ODII_LEGACY_PYTHON=/path/to/.venv-legacy/bin/python  pytest tests/test_parity.py
"""
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "tests" / "baselines"
MODELS = ["yolox-s", "yolov3", "yolov4", "yolov6s", "yolov7"]

pytestmark = pytest.mark.weights


def _load(path):
    return json.loads(Path(path).read_text())


def assert_same(rec, base, box_atol=0.0, score_atol=1e-6):
    assert rec["results"].keys() == base["results"].keys()
    for k, b in base["results"].items():
        r = rec["results"][k]
        assert r["classes"] == b["classes"], k
        np.testing.assert_allclose(r["boxes"], b["boxes"], atol=box_atol, rtol=0, err_msg=k)
        np.testing.assert_allclose(r["scores"], b["scores"], atol=score_atol, rtol=0, err_msg=k)


@pytest.mark.parametrize("model", MODELS)
def test_baseline_file_is_complete(model):
    base = _load(BASELINES / f"{model}.json")
    assert base["device"] == "cpu" and len(base["weights_sha256"]) == 64
    assert len(base["results"]) == 3 * 2  # 3 images x {default, low}


@pytest.mark.parametrize("model", MODELS)
def test_legacy_reproduces_baseline(model, weights_dir, tmp_path):
    src, py = os.environ.get("ODII_LEGACY_SRC"), os.environ.get("ODII_LEGACY_PYTHON")
    if not (src and py):
        pytest.skip("ODII_LEGACY_SRC / ODII_LEGACY_PYTHON not set")
    env = {**os.environ, "ODII_LEGACY_SRC": src, "ODII_WEIGHTS_DIR": str(weights_dir)}
    subprocess.run(
        [py, str(ROOT / "scripts" / "capture_baselines.py"), "--models", model, "--out", str(tmp_path)],
        check=True, env=env, capture_output=True,
    )
    base = _load(BASELINES / f"{model}.json")
    assert _load(tmp_path / f"{model}.json")["weights_sha256"] == base["weights_sha256"]
    assert_same(_load(tmp_path / f"{model}.json"), base)


# ---------- new API (M3) ----------
WEIGHT_FILES = {"yolox-s": "yolox_s.pth", "yolov3": "yolov3.weights", "yolov4": "yolov4.weights",
                "yolov6s": "yolov6s.pt", "yolov7": "yolov7.pt"}
CFG_FILES = {"yolov3": "yolov3.cfg", "yolov4": "yolov4.cfg"}
# model -> (box atol, score atol). Spec: identical integer boxes for v3/v4/v6/v7, YOLOX 1e-3 px.
NEW_API = {"yolox-s": (1e-3, 1e-4), "yolov7": (0.0, 1e-4), "yolov6s": (0.0, 1e-4), "yolov4": (0.0, 1e-4), "yolov3": (0.0, 1e-4)}  # models are added here as they are ported


def _trust(model):
    """YOLOv6 and YOLOv7 checkpoints are pickled models and need trust=True."""
    return {"trust": True} if model in ("yolov6s", "yolov7") else {}


def _to_record(det, conf, iou):
    return {"conf": conf, "iou": iou, "boxes": det.xyxy.tolist(), "scores": det.scores.tolist(),
            "classes": det.class_ids.tolist()}


@pytest.mark.parametrize("model", list(NEW_API))
def test_new_api_matches_baseline(model, weights_dir):
    import cv2

    import odii

    base = _load(BASELINES / f"{model}.json")
    if cv2.__version__.split(".")[:2] != base["opencv"].split(".")[:2]:
        pytest.skip(f"baseline captured with OpenCV {base['opencv']}, have {cv2.__version__} "
                    "(cv2.resize output differs across versions)")
    kw = {"weights": weights_dir / WEIGHT_FILES[model], "device": "cpu", **_trust(model)}
    if model in CFG_FILES:
        kw["config"] = weights_dir / CFG_FILES[model]
    det = odii.load(model, **kw)
    rec = {"results": {}}
    for key, b in base["results"].items():
        img = ROOT / "tests" / "images" / key.split("|")[0]
        rec["results"][key] = _to_record(det(str(img), conf=b["conf"], iou=b["iou"]), b["conf"], b["iou"])
    box_atol, score_atol = NEW_API[model]
    assert_same(rec, base, box_atol=box_atol, score_atol=score_atol)


@pytest.mark.parametrize("model", ["yolov3", "yolov4"])
def test_bundled_cfg_matches_baseline_cfg(model):
    import hashlib
    from importlib.resources import files

    base = _load(BASELINES / f"{model}.json")
    data = files("odii").joinpath(f"data/cfg/{model}.cfg").read_bytes()
    assert hashlib.sha256(data).hexdigest() == base["cfg_sha256"]


def test_all_models_load_in_one_process_and_run(weights_dir):
    """Regression for the legacy YOLOv6/YOLOv7 `utils` collision; also checks alias hygiene."""
    import sys

    import odii

    dets = {}
    for m in ["yolov7", "yolov6s", "yolox-s", "yolov4", "yolov3", "yolov7", "yolov6s"]:
        kw = {"weights": weights_dir / WEIGHT_FILES[m], "device": "cpu", **_trust(m)}
        dets[m] = odii.load(m, **kw)
        out = dets[m](str(ROOT / "tests" / "images" / "test_image.jpg"))
        assert len(out) >= 2, m
    for leaked in ("models", "utils", "yolov6", "yolox", "tool", "pytorchyolo"):
        assert leaked not in sys.modules, leaked
        assert not any(k.startswith(leaked + ".") for k in sys.modules), leaked


# ---------- MPS vs CPU baselines (looser tolerance; MPS math differs) ----------
def _mps_ok():
    try:
        import torch

        return torch.backends.mps.is_available()
    except ImportError:
        return False


@pytest.mark.skipif(not _mps_ok(), reason="MPS not available")
@pytest.mark.parametrize("model", list(NEW_API))
def test_mps_close_to_cpu_baseline(model, weights_dir):
    import cv2

    import odii

    base = _load(BASELINES / f"{model}.json")
    if cv2.__version__.split(".")[:2] != base["opencv"].split(".")[:2]:
        pytest.skip("OpenCV version differs from baseline")
    kw = {"weights": weights_dir / WEIGHT_FILES[model], "device": "mps", **_trust(model)}
    if model in CFG_FILES:
        kw["config"] = weights_dir / CFG_FILES[model]
    det = odii.load(model, **kw)
    assert det.device.type == "mps"
    for key, b in base["results"].items():
        if b["conf"] != 0.5:  # borderline detections may flip near low thresholds; check default only
            continue
        img = ROOT / "tests" / "images" / key.split("|")[0]
        d = det(str(img), conf=b["conf"], iou=b["iou"])
        order = np.argsort(-np.asarray(b["scores"]), kind="stable")
        got = np.argsort(-d.scores, kind="stable")
        assert len(d) == len(b["scores"]), key
        assert d.class_ids[got].tolist() == np.asarray(b["classes"])[order].tolist(), key
        np.testing.assert_allclose(d.xyxy[got], np.asarray(b["boxes"])[order], atol=1.5, err_msg=key)
        np.testing.assert_allclose(d.scores[got], np.asarray(b["scores"])[order], atol=1e-3, err_msg=key)


# ---------- legacy shim: same results as 0.1.x ----------
@pytest.mark.parametrize("model", list(NEW_API))
def test_legacy_shim_matches_baseline(model, weights_dir):
    import cv2

    from odii import INFERENCE

    base = _load(BASELINES / f"{model}.json")
    if cv2.__version__.split(".")[:2] != base["opencv"].split(".")[:2]:
        pytest.skip("OpenCV version differs from baseline")
    legacy_name = {"yolox-s": "yolox_s", "yolov6s": "yolov6"}.get(model, model)
    paths = {"weights": str(weights_dir / WEIGHT_FILES[model]),
             "config": str(weights_dir / CFG_FILES[model]) if model in CFG_FILES else None}
    with pytest.warns(DeprecationWarning):
        inf = INFERENCE(model_name=legacy_name, model_paths=paths, device="cpu")
    rec = {"results": {}}
    for key, b in base["results"].items():
        r = inf.infer_image(str(ROOT / "tests" / "images" / key.split("|")[0]),
                            confidence_threshold=b["conf"], nms_threshold=b["iou"])
        rec["results"][key] = {**b, "boxes": r["boxes"], "scores": r["scores"], "classes": r["classes"]}
        if legacy_name != "yolox_s":
            assert all(isinstance(v, int) for box in r["boxes"] for v in box)
    box_atol, score_atol = NEW_API[model]
    assert_same(rec, base, box_atol=box_atol, score_atol=score_atol)
