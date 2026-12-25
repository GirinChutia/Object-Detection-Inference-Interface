"""Pascal VOC folders, the VOC2007 download, and `odii compare`."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np
import pytest

import odii
from odii import cli
from odii.detections import Detections
from odii.eval import voc
from odii.eval.compare import ModelSpec, compare_models, parse_model, to_markdown
from odii.eval.dataset import EvalDataset, load_dataset

W, H = 64, 48


def _voc(root: Path, split: str = "test", size=(W, H)) -> Path:
    """Three images. Image i has a cat at (5 + i, 7)-(25 + i, 27); image 3 adds a difficult dog."""
    for folder in ("Annotations", "JPEGImages", "ImageSets/Main"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    for i in (1, 2, 3):
        img = np.zeros((H, W, 3), np.uint8)
        img[:, :, 2] = i * 60  # survives JPEG; tells the stub which image it has
        cv2.imwrite(str(root / f"JPEGImages/{i:06d}.jpg"), img)
        obj = (
            "<object><name>{}</name><difficult>{}</difficult><bndbox><xmin>{}</xmin>"
            "<ymin>7</ymin><xmax>{}</xmax><ymax>27</ymax></bndbox></object>"
        )
        objects = obj.format("cat", 0, 5 + i, 25 + i)
        if i == 3:
            objects += obj.format("dog", 1, 40, 60)
        (root / f"Annotations/{i:06d}.xml").write_text(
            f"<annotation><filename>{i:06d}.jpg</filename><size><width>{size[0]}</width>"
            f"<height>{size[1]}</height><depth>3</depth></size>{objects}</annotation>"
        )
    (root / f"ImageSets/Main/{split}.txt").write_text("000001\n000002\n000003\n")
    (root / f"ImageSets/Main/cat_{split}.txt").write_text("000001  1\n")
    return root


class _Stub:
    """Finds the cat in every image whose id is in ``finds``."""

    def __init__(self, finds=(1, 2, 3)):
        self.finds = finds
        self.class_names = ["cat", "dog"]

    def warmup(self):
        pass

    def __call__(self, image, conf=None, iou=None, batch_size=8):
        if isinstance(image, list):
            return [self(im) for im in image]
        if not isinstance(image, np.ndarray):
            image = cv2.imread(str(image))
        i = round(float(image[..., 2].mean()) / 60)
        boxes = [[4 + i, 6, 25 + i, 27]] if i in self.finds else []
        return Detections(np.array(boxes, np.float32).reshape(-1, 4),
                          np.full(len(boxes), 0.9, np.float32),
                          np.zeros(len(boxes), np.int64), self.class_names)


def _specs(tmp_path: Path, *names: str) -> list[ModelSpec]:
    out = []
    for name in names:
        weights = tmp_path / f"{name}.pth"
        weights.write_text(name)
        out.append(ModelSpec(name, name, str(weights)))
    return out


# -- VOC folders -------------------------------------------------------------------------


def test_voc_boxes_are_zero_based_and_difficult_objects_are_ignored(tmp_path):
    ds = load_dataset(_voc(tmp_path / "VOC2007"))
    assert ds.class_names == ["cat", "dog"]
    assert ds.images[0].boxes.tolist() == [[5, 6, 26, 27]]
    assert ds.images[0].area.tolist() == [21 * 21]
    assert ds.images[2].crowd.tolist() == [False, True]


def test_voc_perfect_detector_scores_one_without_the_difficult_dog(tmp_path):
    pytest.importorskip("hotcoco")
    report = odii.evaluate(_Stub(), _voc(tmp_path / "VOC2007"))
    assert report.map == pytest.approx(1.0)


def test_voc_devkit_folder_finds_the_only_dataset_and_refuses_two(tmp_path):
    _voc(tmp_path / "VOCdevkit" / "VOC2007")
    assert len(load_dataset(tmp_path / "VOCdevkit")) == 3
    assert len(load_dataset(tmp_path)) == 3
    _voc(tmp_path / "VOCdevkit" / "VOC2012")
    with pytest.raises(ValueError, match="more than one VOC dataset"):
        load_dataset(tmp_path / "VOCdevkit")


def test_voc_split_defaults_to_test_then_val(tmp_path):
    root = _voc(tmp_path / "VOC2012", split="val")
    assert len(load_dataset(root)) == 3
    with pytest.raises(ValueError, match=r"no 'test' split \(available: val\)"):
        load_dataset(root, split="test")


def test_voc_reads_the_image_when_the_xml_has_no_size(tmp_path):
    ds = load_dataset(_voc(tmp_path / "VOC2007", size=(0, 0)))
    assert (ds.images[0].width, ds.images[0].height) == (W, H)


@pytest.mark.parametrize("text", ["<annotation>", "<annotation><object/></annotation>"])
def test_voc_bad_annotation_names_the_file(tmp_path, text):
    root = _voc(tmp_path / "VOC2007")
    (root / "Annotations/000002.xml").write_text(text)
    with pytest.raises(ValueError, match="000002.xml: not a valid VOC annotation"):
        load_dataset(root)


def test_from_voc_rejects_another_folder(tmp_path):
    with pytest.raises(ValueError, match="not a VOC folder"):
        EvalDataset.from_voc(tmp_path)


# -- download ----------------------------------------------------------------------------


@pytest.fixture
def archive(tmp_path, monkeypatch):
    src = _voc(tmp_path / "src" / "VOC2007")
    path = tmp_path / "voc.tar"
    evil = tmp_path / "evil.txt"
    evil.write_text("x")
    with tarfile.open(path, "w") as tar:
        tar.add(src, "VOCdevkit/VOC2007")
        tar.add(evil, "VOCdevkit/VOC2007/JPEGImages/../../../../escaped.txt")
        tar.add(evil, "../outside.txt")
    monkeypatch.setattr(voc, "_URL", path.as_uri())
    monkeypatch.setattr(voc, "_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    return path


def test_voc2007_downloads_once_and_stays_in_its_folder(tmp_path, monkeypatch, archive):
    cache = tmp_path / "a" / "b" / "cache"
    monkeypatch.setenv("ODII_CACHE_DIR", str(cache))
    assert len(load_dataset("voc2007")) == 3
    assert [p.name for p in (cache / "datasets").iterdir()] == ["VOC2007"]
    assert not list(tmp_path.rglob("outside.txt"))
    assert all(cache in p.parents for p in tmp_path.rglob("escaped.txt"))
    archive.unlink()  # the second call must not need it
    assert len(load_dataset("VOC2007")) == 3
    with pytest.raises(ValueError, match="only a test split"):
        load_dataset("voc2007", split="val")


def test_voc2007_bad_download_leaves_nothing(tmp_path, monkeypatch, archive):
    monkeypatch.setattr(voc, "_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="incomplete or has changed"):
        voc.download_voc2007(tmp_path / "data")
    assert list((tmp_path / "data").iterdir()) == []


# -- compare -----------------------------------------------------------------------------


def test_compare_writes_results_resumes_and_keeps_going_after_a_failure(tmp_path):
    pytest.importorskip("hotcoco")
    ds = load_dataset(_voc(tmp_path / "VOC2007"))
    models = _specs(tmp_path, "good", "broken", "weak")
    loaded = []

    def load(spec):
        loaded.append(spec.label)
        if spec.label == "broken":
            raise ValueError("bad file")
        return _Stub((1, 2, 3) if spec.label == "good" else (1,))

    def run():
        return compare_models(models, ds, tmp_path / "out", load=load, runs=2)

    doc = run()
    assert [r["model"] for r in doc["results"]] == ["good", "weak"]
    assert doc["results"][0]["metrics"]["AP"] > doc["results"][1]["metrics"]["AP"]
    assert doc["failed"] == [{"model": "broken", "error": "bad file"}]
    assert json.loads((tmp_path / "out/results.json").read_text()) == doc
    text = (tmp_path / "out/results.md").read_text()
    assert "| good | PyTorch |" in text and "- broken: bad file" in text
    assert f"| cpu | {doc['env']['cpu']} |" in text

    loaded.clear()
    assert run()["results"] == doc["results"]
    assert loaded == ["broken"]  # finished models aren't measured again

    Path(models[0].weights).write_text("retrained")
    loaded.clear()
    run()
    assert loaded == ["good", "broken"]


def test_compare_doesnt_export_a_model_that_failed(tmp_path):
    ds = load_dataset(_voc(tmp_path / "VOC2007"))

    def load(spec):
        raise ValueError("bad file")

    doc = compare_models(_specs(tmp_path, "m"), ds, tmp_path / "out", load=load, export=True)
    assert [f["model"] for f in doc["failed"]] == ["m"]
    assert "Failed:" in to_markdown(doc)


def test_compare_and_voc_dont_import_torch():
    code = "import sys, odii.eval.compare, odii.eval.voc; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_compare_refuses_repeated_names(tmp_path):
    ds = load_dataset(_voc(tmp_path / "VOC2007"))
    with pytest.raises(ValueError, match="more than one model is called m"):
        compare_models(_specs(tmp_path, "m", "m"), ds, tmp_path / "out", load=None)


def test_parse_model(tmp_path):
    weights = tmp_path / "w=1.pth"
    weights.write_text("")
    assert parse_model(f"yolox_s={weights}") == ModelSpec("yolox-s", "yolox-s", str(weights))
    assert parse_model("rfdetr-n").weights == "Roboflow/rf-detr-nano"
    onnx = tmp_path / "best.onnx"
    onnx.write_text("")
    assert parse_model(str(onnx)).is_file
    with pytest.raises(ValueError, match="needs a weights file"):
        parse_model("yolox-s")
    with pytest.raises(FileNotFoundError, match="nope.pth"):
        parse_model("yolox-s=nope.pth")
    with pytest.raises(KeyError, match="Unknown model"):
        parse_model("nope")


def test_cli_compare(tmp_path, monkeypatch, capsys):
    pytest.importorskip("hotcoco")
    root = _voc(tmp_path / "VOC2007")
    weights = tmp_path / "w.pth"
    weights.write_text("")
    monkeypatch.setattr(odii, "load", lambda *a, **k: _Stub())
    args = ["compare", str(root), f"yolox-s={weights}", "--out", str(tmp_path / "o"), "--runs", "2"]
    assert cli.main(args) == 0
    assert "| yolox-s | PyTorch |" in capsys.readouterr().out
    assert cli.main(["compare", str(root), "yolox-s=nope.pth"]) == 2
    assert "weights file not found" in capsys.readouterr().err
