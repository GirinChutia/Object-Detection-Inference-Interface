"""`odii eval`, `odii.evaluate` import hygiene, and one real-weights accuracy check."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import odii
from odii import cli
from odii.detections import Detections

W, H = 64, 48
NAMES = ["cat", "dog"]
IMAGES = Path(__file__).resolve().parent / "images"


def _png(path: Path, image_id: int) -> None:
    """Blank image whose pixel [0, 0, 2] stores the image id, so a stub can find its answer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[0, 0, 2] = image_id
    cv2.imwrite(str(path), img)


def _box(i: int) -> list[float]:
    return [4.0 + i, 6.0 + i, 24.0 + i, 26.0 + i]  # xyxy, inside the image


def _cls(i: int) -> int:
    return i % 2  # odd ids are dogs, even ids are cats


def _coco(root: Path, n: int = 10) -> tuple[Path, dict[int, tuple]]:
    """COCO json with one box per image. Returns the path and each image's ground truth."""
    images, anns, truth = [], [], {}
    for i in range(1, n + 1):
        fname = f"img{i:02d}.png"
        _png(root / fname, i)
        images.append({"id": i, "file_name": fname, "width": W, "height": H})
        x1, y1, x2, y2 = _box(i)
        anns.append({
            "id": i, "image_id": i, "category_id": _cls(i) + 1,
            "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0,
        })
        truth[i] = ([_box(i)], [_cls(i)])
    doc = {
        "images": images,
        "annotations": anns,
        "categories": [{"id": k + 1, "name": n} for k, n in enumerate(NAMES)],
    }
    path = root / "instances.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path, truth


def _yolo(root: Path, n: int = 10) -> Path:
    """YOLO folder with the same images and boxes as _coco. Ids follow sorted file names."""
    for i in range(1, n + 1):
        img = root / "images" / "val" / f"img{i:02d}.png"
        _png(img, i)
        label = root / "labels" / "val" / f"img{i:02d}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        x1, y1, x2, y2 = _box(i)
        cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
        label.write_text(f"{_cls(i)} {cx:.6f} {cy:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
    (root / "data.yaml").write_text("val: images/val\nnames:\n  - cat\n  - dog\n")
    return root / "data.yaml"


class _Stub:
    """Detector double: returns the canned answer for the image id in its pixel marker."""

    def __init__(self, answers: dict[int, tuple], names=NAMES):
        self.answers = answers
        self.class_names = list(names)
        self.events: list[str] = []

    def warmup(self) -> None:
        self.events.append("warmup")

    def __call__(self, image, conf=None, iou=None, batch_size=8):
        if isinstance(image, list):
            return [self(im, conf=conf, iou=iou) for im in image]
        self.events.append("detect")
        boxes, cls = self.answers.get(int(image[0, 0, 2]), ([], []))
        n = len(boxes)
        return Detections(
            np.asarray(boxes, np.float32).reshape(-1, 4),
            np.full(n, 0.9, np.float32),
            np.asarray(cls, np.int64),
            self.class_names,
        )


def _perfect(truth: dict[int, tuple]) -> _Stub:
    return _Stub(truth)


def _half(truth: dict[int, tuple]) -> _Stub:
    """Finds only the even-id images, which are all cats: dog AP is 0, so mean AP is 0.5."""
    return _Stub({i: v for i, v in truth.items() if i % 2 == 0})


def _install(monkeypatch, det) -> list:
    calls: list = []

    def fake_load(name, **kwargs):
        calls.append((name, kwargs))
        return det

    monkeypatch.setattr(odii, "load", fake_load)
    return calls


@pytest.fixture
def coco(tmp_path):
    return _coco(tmp_path / "data")


# ---- output -----------------------------------------------------------------


def test_markdown_report_on_coco(tmp_path, monkeypatch, capsys, coco):
    path, truth = coco
    det = _perfect(truth)
    _install(monkeypatch, det)
    assert cli.main(["eval", "det-a", str(path)]) == 0
    out = capsys.readouterr()
    assert out.out.startswith("## det-a\n")
    assert "| AP | 100.0 |" in out.out
    assert "Operating point" in out.out
    assert "evaluating" not in out.err  # stderr is not a terminal here
    assert det.events[0] == "warmup"


def test_json_output_is_only_json(tmp_path, monkeypatch, capsys, coco):
    path, truth = coco
    _install(monkeypatch, _perfect(truth))
    assert cli.main(["eval", "det-a", str(path), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)  # the whole stdout must parse
    assert doc["name"] == "det-a"
    assert doc["num_images"] == 10
    assert doc["metrics"]["AP"] == pytest.approx(1.0)
    assert "comparison" not in doc


def test_yolo_yaml_and_folder(tmp_path, monkeypatch, capsys):
    root = tmp_path / "yolo"
    yaml_path = _yolo(root)
    truth = {i: ([_box(i)], [_cls(i)]) for i in range(1, 11)}
    _install(monkeypatch, _perfect(truth))
    for data in (yaml_path, root):
        assert cli.main(["eval", "det-a", str(data), "--json"]) == 0
        doc = json.loads(capsys.readouterr().out)
        assert doc["num_images"] == 10
        assert doc["metrics"]["AP"] == pytest.approx(1.0)


def test_limit_takes_a_subset(tmp_path, monkeypatch, capsys, coco):
    path, truth = coco
    _install(monkeypatch, _perfect(truth))
    assert cli.main(["eval", "det-a", str(path), "--limit", "3", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["num_images"] == 3


def test_enhancer_wraps_the_name(tmp_path, monkeypatch, capsys, coco):
    path, truth = coco
    _install(monkeypatch, _perfect(truth))
    monkeypatch.setattr(odii, "tta", lambda det: det)
    assert cli.main(["eval", "det-a", str(path), "--enhancer", "tta", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["name"] == "tta(det-a)"


def test_out_creates_folders(tmp_path, monkeypatch, capsys, coco):
    path, truth = coco
    _install(monkeypatch, _perfect(truth))
    out = tmp_path / "a" / "b" / "report.json"
    assert cli.main(["eval", "det-a", str(path), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["metrics"]["AP"] == pytest.approx(1.0)
    assert "| AP |" in capsys.readouterr().out  # markdown still goes to stdout


def test_progress_line_only_on_a_terminal(tmp_path, monkeypatch, capsys, coco):
    path, truth = coco
    _install(monkeypatch, _perfect(truth))

    class _Tty(io.StringIO):
        def isatty(self):
            return True

    tty = _Tty()
    monkeypatch.setattr(sys, "stderr", tty)
    assert cli.main(["eval", "det-a", str(path), "--json"]) == 0
    assert "evaluating 10/10 images" in tty.getvalue()
    assert tty.getvalue().endswith("\n")


# ---- baseline and regression ------------------------------------------------


def test_save_then_compare_with_baseline(tmp_path, monkeypatch, capsys, coco):
    path, truth = coco
    saved = tmp_path / "runs" / "good.json"  # the folder does not exist yet
    _install(monkeypatch, _perfect(truth))
    assert cli.main(["eval", "good", str(path), "--save-predictions", str(saved)]) == 0
    assert saved.is_file()
    capsys.readouterr()

    _install(monkeypatch, _half(truth))
    assert cli.main(["eval", "half", str(path), "--baseline-predictions", str(saved),
                     "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    comp = doc["comparison"]
    assert comp["baseline"] == "good" and comp["candidate"] == "half"
    assert comp["deltas"]["AP"] == pytest.approx(-0.5)
    assert comp["ci"]["AP"] is not None


def test_markdown_comparison_follows_the_report(tmp_path, monkeypatch, capsys, coco):
    path, truth = coco
    saved = tmp_path / "good.json"
    _install(monkeypatch, _perfect(truth))
    cli.main(["eval", "good", str(path), "--save-predictions", str(saved)])
    capsys.readouterr()
    _install(monkeypatch, _half(truth))
    assert cli.main(["eval", "half", str(path), "--baseline-predictions", str(saved)]) == 0
    out = capsys.readouterr().out
    assert out.index("## half\n") < out.index("## half vs good")


@pytest.mark.parametrize(("limit", "code"), [(49, 1), (51, 0)])
def test_max_ap_drop_uses_points(tmp_path, monkeypatch, capsys, coco, limit, code):
    # The drop is 50 AP points. The flag is in points, so 49 fails and 51 passes.
    path, truth = coco
    saved = tmp_path / "good.json"
    _install(monkeypatch, _perfect(truth))
    cli.main(["eval", "good", str(path), "--save-predictions", str(saved)])
    capsys.readouterr()
    _install(monkeypatch, _half(truth))
    rc = cli.main(["eval", "half", str(path), "--baseline-predictions", str(saved),
                   "--max-ap-drop", str(limit)])
    captured = capsys.readouterr()
    assert rc == code
    assert "## half" in captured.out  # the report prints before the check
    assert ("dropped by" in captured.err) == (code == 1)


def test_max_ap_drop_passes_when_nothing_dropped(tmp_path, monkeypatch, capsys, coco):
    path, truth = coco
    saved = tmp_path / "good.json"
    _install(monkeypatch, _perfect(truth))
    cli.main(["eval", "good", str(path), "--save-predictions", str(saved)])
    capsys.readouterr()
    _install(monkeypatch, _perfect(truth))
    assert cli.main(["eval", "same", str(path), "--baseline-predictions", str(saved),
                     "--max-ap-drop", "0"]) == 0


def test_max_ap_drop_needs_a_baseline(tmp_path, monkeypatch, capsys, coco):
    path, truth = coco
    _install(monkeypatch, _perfect(truth))
    assert cli.main(["eval", "det-a", str(path), "--max-ap-drop", "1"]) == 2
    assert "needs --baseline-predictions" in capsys.readouterr().err


def test_negative_max_ap_drop_is_rejected(tmp_path, monkeypatch, capsys, coco):
    path, truth = coco
    saved = tmp_path / "good.json"
    _install(monkeypatch, _perfect(truth))
    cli.main(["eval", "good", str(path), "--save-predictions", str(saved)])
    assert cli.main(["eval", "det-a", str(path), "--baseline-predictions", str(saved),
                     "--max-ap-drop", "-1"]) == 2


def test_bad_baseline_fails_before_the_detector_runs(tmp_path, monkeypatch, capsys, coco):
    path, truth = coco
    bad = tmp_path / "bad.json"
    bad.write_text("not json", encoding="utf-8")
    det = _perfect(truth)
    _install(monkeypatch, det)
    assert cli.main(["eval", "det-a", str(path), "--baseline-predictions", str(bad)]) == 2
    assert det.events == []
    assert "error:" in capsys.readouterr().err


def test_unreadable_baseline_is_a_usage_error(tmp_path, monkeypatch, capsys, coco):
    path, truth = coco
    det = _perfect(truth)
    _install(monkeypatch, det)
    assert cli.main(["eval", "det-a", str(path), "--baseline-predictions", str(tmp_path)]) == 2
    assert det.events == []
    assert "Traceback" not in capsys.readouterr().err


def test_baseline_from_another_subset_is_rejected_early(tmp_path, monkeypatch, capsys, coco):
    path, truth = coco
    saved = tmp_path / "subset.json"
    _install(monkeypatch, _perfect(truth))
    cli.main(["eval", "good", str(path), "--limit", "4", "--save-predictions", str(saved)])
    capsys.readouterr()
    det = _perfect(truth)
    _install(monkeypatch, det)
    assert cli.main(["eval", "det-a", str(path), "--baseline-predictions", str(saved)]) == 2
    assert det.events == []


# ---- failures ----------------------------------------------------------------


def test_missing_hotcoco_fails_before_the_detector_runs(tmp_path, monkeypatch, capsys, coco):
    path, truth = coco
    monkeypatch.setitem(sys.modules, "hotcoco", None)  # makes find_spec report it missing
    det = _perfect(truth)
    _install(monkeypatch, det)
    assert cli.main(["eval", "det-a", str(path)]) == 2
    err = capsys.readouterr().err
    assert 'pip install "pyodii[eval]"' in err
    assert det.events == []


def test_bad_dataset_path_exits_2(tmp_path, monkeypatch, capsys):
    _install(monkeypatch, _perfect({}))
    assert cli.main(["eval", "det-a", str(tmp_path / "missing.json")]) == 2
    assert "error:" in capsys.readouterr().err


def test_images_flag_is_refused_for_yolo(tmp_path, monkeypatch, capsys):
    yaml_path = _yolo(tmp_path / "yolo")
    _install(monkeypatch, _perfect({}))
    assert cli.main(["eval", "det-a", str(yaml_path), "--images", str(tmp_path)]) == 2


def test_conf_above_operating_conf_exits_2(tmp_path, monkeypatch, capsys, coco):
    path, truth = coco
    _install(monkeypatch, _perfect(truth))
    assert cli.main(["eval", "det-a", str(path), "--conf", "0.6"]) == 2


def test_trust_is_forwarded(tmp_path, monkeypatch, coco):
    path, truth = coco
    calls = _install(monkeypatch, _perfect(truth))
    cli.main(["eval", "yolox-s", str(path), "--weights", "w.pth", "--trust", "--json"])
    cli.main(["eval", "yolox-s", str(path), "--weights", "w.pth", "--json"])
    assert calls[0][1]["trust"] is True
    assert calls[0][1]["weights"] == "w.pth"
    assert "trust" not in calls[1][1]


# ---- imports -----------------------------------------------------------------


def test_evaluate_import_does_not_load_torch_or_hotcoco():
    code = (
        "import sys\n"
        "import odii\n"
        "odii.evaluate, odii.evaluate_predictions, odii.load_dataset\n"
        "from odii.eval import EvalComparison, EvalDataset, EvalReport\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
        "assert 'hotcoco' not in sys.modules, 'hotcoco was imported'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True,
                          text=True)
    assert proc.returncode == 0, proc.stderr


# ---- real weights ------------------------------------------------------------


@pytest.mark.weights
def test_yolox_s_ap50_on_its_own_detections(weights_dir, tmp_path):
    det = odii.load("yolox-s", weights=weights_dir / "yolox_s.pth", device="cpu")
    names = ["test_image.jpg", "crowded_474028.jpg", "portrait_303818.jpg"]
    images, anns = [], []
    for i, fname in enumerate(names, start=1):
        img = cv2.imread(str(IMAGES / fname))
        h, w = img.shape[:2]
        images.append({"id": i, "file_name": fname, "width": w, "height": h})
        # Same NMS threshold as evaluate, so the ground truth is the model's own output.
        found = det(img, conf=0.5, iou=0.65)
        for box, cls in zip(found.xyxy, found.class_ids):
            x1, y1, x2, y2 = (float(v) for v in box)
            anns.append({
                "id": len(anns) + 1, "image_id": i, "category_id": int(cls) + 1,
                "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1),
                "iscrowd": 0,
            })
    assert anns, "the model should find something in these images"
    gt = {
        "images": images,
        "annotations": anns,
        "categories": [{"id": k + 1, "name": n} for k, n in enumerate(det.class_names)],
    }
    gt_path = tmp_path / "gt.json"
    gt_path.write_text(json.dumps(gt), encoding="utf-8")
    report = odii.evaluate(det, gt_path, images_dir=IMAGES)
    assert report.map50 > 0.9
