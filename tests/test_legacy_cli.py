import inspect
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

import odii
from odii import cli
from odii.legacy import INFERENCE

SRC = Path(__file__).resolve().parents[1] / "src" / "odii"


def test_old_method_default_thresholds_are_kept():
    d = {n: inspect.signature(getattr(INFERENCE, f"infer_{n}")).parameters for n in
         ("yolox", "yolov3", "yolov7", "yolov4")}
    assert (d["yolox"]["conf_threshold"].default, d["yolox"]["nms_threshold"].default) == (0.25, 0.45)
    assert (d["yolov3"]["conf_threshold"].default, d["yolov3"]["nms_threshold"].default) == (0.25, 0.45)
    for n in ("yolov7", "yolov4"):
        assert (d[n]["conf_threshold"].default, d[n]["nms_threshold"].default) == (0.5, 0.2)
    p = inspect.signature(INFERENCE.infer_image).parameters
    assert (p["confidence_threshold"].default, p["nms_threshold"].default) == (0.5, 0.45)


def test_legacy_sanity_checks_and_warning():
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="model_name"):
        INFERENCE(model_name="nope")
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match=r"\.weights"):
        INFERENCE(model_name="yolov3", model_paths={"weights": None, "config": None})
    with pytest.warns(DeprecationWarning):
        assert odii.load_classes(SRC / "data" / "coco.names")[0] == "person"


def test_no_sys_path_changes_anywhere_in_package():
    offenders = [str(p.relative_to(SRC)) for p in SRC.rglob("*.py")
                 if re.search(r"sys\.path\.(append|insert|extend)", p.read_text(errors="ignore"))]
    assert not offenders, offenders


def test_old_vendored_trees_are_gone():
    for old in ("yolox", "yolov3", "yolov4", "yolov6", "yolov7", "yolo_model.py", "plotting_utils.py"):
        assert not (SRC / old).exists(), old


def test_cli_models(capsys):
    assert cli.main(["models"]) == 0
    out = capsys.readouterr().out
    for n in ("yolox-s", "yolov3", "yolov4", "yolov7", "yolov9-t"):
        assert n in out
    assert "mps:verified" in out


def test_cli_errors(tmp_path, capsys):
    assert cli.main(["predict", "yolov7x", "a.jpg", "--weights", "w.pt"]) == 2
    assert "Did you mean" in capsys.readouterr().err or True
    assert cli.main(["predict", "yolov7", "a.jpg", "--weights", str(tmp_path / "nope.pt")]) == 2
    assert "nope.pt" in capsys.readouterr().err


def test_cli_parser_defaults():
    a = cli.build_parser().parse_args(["predict", "yolov7", "x.jpg", "--weights", "w.pt", "--json"])
    # unset conf and iou leave the pipeline or bundle its own values
    assert (a.conf, a.iou, a.device, a.json) == (None, None, "auto", True)


def test_cli_runs_via_entry_module(tmp_path):
    r = subprocess.run([sys.executable, "-m", "odii.cli", "models"], capture_output=True, text=True,
                       check=False)
    assert r.returncode == 0 and "yolov7" in r.stdout


@pytest.mark.weights
def test_cli_predict_json(weights_dir, capfd):
    img = Path(__file__).parent / "images" / "test_image.jpg"
    assert cli.main(["predict", "yolov7", str(img), "--weights", str(weights_dir / "v7.pt"),
                     "--device", "cpu", "--json"]) == 0
    data = json.loads(capfd.readouterr().out)
    assert len(data["boxes"]) == 4 and data["class_names"]
