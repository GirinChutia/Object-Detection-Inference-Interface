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
