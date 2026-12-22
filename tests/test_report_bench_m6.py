from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import odii
from odii.cli import main
from odii.detections import Detections
from odii.pipeline import Pipeline
from odii.stages import ModelStage, Postprocessor, PreprocessMeta, Preprocessor

ROOT = Path(__file__).resolve().parents[1]


class Fake:
    def __init__(self, boxes, scores, names=("cat",)):
        self.boxes, self.scores, self.class_names = boxes, scores, list(names)

    def __call__(self, image, conf=None, iou=None, batch_size=8):
        if isinstance(image, list):
            return [self(im) for im in image]
        return Detections(self.boxes, self.scores, [0] * len(self.scores), self.class_names)


class Pre(Preprocessor):
    def __call__(self, image, device):
        h, w = image.shape[:2]
        return np.zeros((1, 3, 8, 8), np.float32), PreprocessMeta((h, w), (8, 8))


class Model(ModelStage):
    is_torch = False
    runtime_name = "fake"

    def __call__(self, x):
        return np.zeros((len(x), 1))


class Post(Postprocessor):
    def __call__(self, raw, meta, conf, iou):
        return Detections([[1, 1, 5, 5]], [0.9], [0], ["cat"])


def _pipe():
    return Pipeline(Pre(), Model(), Post(), class_names=["cat"])


def _images(tmp_path, n=2):
    paths = []
    for i in range(n):
        p = tmp_path / f"img{i}.png"
        cv2.imwrite(str(p), np.full((120, 160, 3), 40 * i, np.uint8))
        paths.append(str(p))
    return paths


def test_html_report_is_self_contained_and_escaped(tmp_path):
    base = Fake([[10, 10, 50, 50], [60, 60, 100, 100]], [0.9, 0.8], ["<script>x</script>"])
    cand = Fake([[10, 10, 50, 50]], [0.7], ["<script>x</script>"])
    report = odii.diff(base, cand, _images(tmp_path))
    out = tmp_path / "sub" / "diff.html"
    report.to_html(out)
    text = out.read_text()
    assert text.count("data:image/jpeg;base64,") == 4
    assert "<script>x" not in text
    assert "http://" not in text and "https://" not in text
    assert "Not collected" in text


def test_report_handles_arrays_16bit_and_empty(tmp_path):
    deep = np.arange(64 * 64, dtype=np.uint16).reshape(64, 64)
    report = odii.diff(Fake([[1, 1, 30, 30]], [0.9]), Fake([], []), [deep])
    report.to_html(tmp_path / "a.html")
    assert "data:image/jpeg" in (tmp_path / "a.html").read_text()
    odii.diff(Fake([], []), Fake([], []), []).to_html(tmp_path / "b.html")
    assert "No images differ" in (tmp_path / "b.html").read_text()


def test_stage_breakdown(tmp_path):
    report = odii.diff(_pipe(), _pipe(), _images(tmp_path), stages=True)
    assert set(report.stage_ms["baseline"]) == {"pre", "model", "post"}
    report.to_html(tmp_path / "s.html")
    assert "median ms" in (tmp_path / "s.html").read_text()


def test_bench_pipeline_and_plain_detector(tmp_path):
    report = odii.bench(
        {"pipe": _pipe(), "fake": Fake([], [])}, _images(tmp_path), batch_sizes=(1, 3),
        runs=3, warmup=1,
    )
    assert [(r.name, r.batch_size) for r in report.rows] == [
        ("pipe", 1), ("pipe", 3), ("fake", 1), ("fake", 3)]
    assert report.rows[0].model_ms is not None and report.rows[2].model_ms is None
    assert report.rows[0].runtime == "fake" and report.rows[0].p95_ms >= report.rows[0].p50_ms
    assert json.loads(report.to_json())["results"][1]["batch_size"] == 3
    assert "| pipe |" in report.to_markdown()


@pytest.mark.parametrize("kw", [{"runs": 0}, {"warmup": -1}, {"batch_sizes": (0,)},
                                {"images": []}])
def test_bench_rejects_bad_params(kw):
    with pytest.raises(ValueError):
        odii.bench(Fake([], []), **kw)


def test_cli_diff_and_bench(tmp_path, monkeypatch, capsys):
    _images(tmp_path)
    dets = {"a": Fake([[1, 1, 50, 50]], [0.9]), "b": Fake([], [])}
    for d in dets.values():
        d.warmup = lambda **kw: None
    monkeypatch.setattr(odii, "load", lambda name, **kw: dets[name], raising=False)
    report = tmp_path / "r.html"
    assert main(["diff", "a", "b", str(tmp_path), "--report", str(report)]) == 0
    assert report.is_file()
    assert json.loads(capsys.readouterr().out)["miss_rate"] == 1.0
    assert main(["diff", "a", "b", str(tmp_path), "--assert-no-regression"]) == 1
    assert main(["diff", "a", "b", str(tmp_path / "nope.jpg")]) == 2
    out = tmp_path / "bench.json"
    assert main(["bench", "a", "--runs", "2", "--warmup", "0", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["results"][0]["name"] == "a"


def test_run_all(tmp_path):
    spec = importlib.util.spec_from_file_location("run_all", ROOT / "benchmarks" / "run_all.py")
    run_all = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_all)
    assert run_all.main(["--suites", "nope"]) == 2
    assert run_all.main(["--suites", "tta"]) == 2  # model suite without --weights
    args = run_all.parse_args(["--weights", "w.pt", "--bundle", "b"])
    deploy = run_all.build_command("deployment", args, tmp_path)
    assert "--bundle" in deploy and "--device" not in deploy
    assert "--model" not in run_all.build_command("fusion", args, tmp_path)
