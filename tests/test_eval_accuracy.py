"""Accuracy evaluator: metrics, class matching, operating point, predictions file, compare."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import pytest

import odii
from odii.detections import Detections
from odii.eval import accuracy
from odii.eval.accuracy import ImagePredictions, evaluate, evaluate_predictions
from odii.eval.dataset import EvalDataset, EvalImage

W = H = 200
KEYS = ("AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl")


def _image(tmp_path, image_id, boxes, class_ids, crowd=None, size=(W, H), write=True):
    """Dataset image on disk. Pixel [0, 0, 2] stores the id so stubs can find their answer."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    crowd = np.zeros(len(boxes), dtype=bool) if crowd is None else np.asarray(crowd, dtype=bool)
    path = tmp_path / f"img_{image_id}.png"
    if write:
        img = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        img[0, 0, 2] = image_id
        cv2.imwrite(str(path), img)
    return EvalImage(
        id=image_id,
        path=path,
        width=size[0],
        height=size[1],
        boxes=boxes,
        class_ids=np.asarray(class_ids, dtype=np.int64).reshape(-1),
        crowd=crowd,
        area=(boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
    )


def _dataset(images, names):
    return EvalDataset(images=list(images), class_names=list(names), source="test")


class _Scripted:
    """Batched detector returning canned Detections keyed by the marker pixel."""

    def __init__(self, answers, class_names):
        self.answers = answers
        self.class_names = list(class_names)
        self.batch_sizes = []

    def __call__(self, image, conf=None, iou=None, batch_size=8):
        if isinstance(image, list):
            self.batch_sizes.append(len(image))
            return [self._one(im) for im in image]
        return self._one(image)

    def _one(self, image):
        return self.answers.get(int(image[0, 0, 2]), Detections.empty(self.class_names))


def _perfect(images, names, score=0.9):
    """Detections equal to the ground truth, with the dataset's own class names."""
    return {
        im.id: Detections(im.boxes, np.full(len(im.boxes), score), im.class_ids, list(names))
        for im in images
    }


def test_metrics_match_pycocotools_on_random_data():
    pycocotools_coco = pytest.importorskip("pycocotools.coco")
    pycocotools_eval = pytest.importorskip("pycocotools.cocoeval")
    rng = np.random.default_rng(7)
    names = ["cat", "dog", "bird"]
    images, coco_preds = [], []
    # non-contiguous ids; the third image has no ground truth at all
    for k, image_id in enumerate([3, 17, 40, 101, 250, 777]):
        n = 0 if k == 2 else int(rng.integers(1, 8))
        xy = rng.uniform(0, 150, (n, 2))
        wh = rng.uniform(5, 50, (n, 2))
        boxes = np.hstack([xy, xy + wh])
        cls = rng.integers(0, 3, n)
        crowd = rng.random(n) < 0.2
        images.append(_image(Path("."), image_id, boxes, cls, crowd, write=False))
        for box, c in zip(boxes, cls):
            if rng.random() < 0.8:
                for _ in range(int(rng.integers(1, 3))):
                    jitter = rng.normal(0, 4, 4)
                    pb = (box + jitter).astype(np.float32).astype(np.float64)
                    coco_preds.append((image_id, int(c), pb, float(rng.uniform(0.01, 1))))
        if rng.random() < 0.5:  # a false positive
            fp = rng.uniform(0, 150, 2)
            coco_preds.append((image_id, int(rng.integers(0, 3)), np.r_[fp, fp + 20], 0.4))
    ds = _dataset(images, names)
    preds = [
        ImagePredictions(
            image_id=im.id,
            boxes=np.array([b for i, _, b, _ in coco_preds if i == im.id], np.float32).reshape(-1, 4),
            scores=np.array([s for i, _, _, s in coco_preds if i == im.id], np.float32),
            class_ids=np.array([c for i, c, _, _ in coco_preds if i == im.id], np.int64),
        )
        for im in images
    ]
    report = accuracy._build_report(
        ds, preds, name="t", conf=0.001, iou=0.65, ms_per_image=0.0,
        missing_classes=[], ignored_detections=0, operating_conf=0.5,
    )
    gt = ds.to_coco_dict()  # category id = class index + 1, names untouched
    dts = [
        {"image_id": i, "category_id": c + 1, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]],
         "score": s}
        for i, c, b, s in coco_preds
    ]
    coco_gt = pycocotools_coco.COCO()
    coco_gt.dataset = gt
    coco_gt.createIndex()
    ev = pycocotools_eval.COCOeval(coco_gt, coco_gt.loadRes(dts), "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    for key, expected in zip(KEYS, ev.stats):
        if expected == -1:
            assert report.metrics[key] is None, key
        else:
            assert report.metrics[key] == pytest.approx(expected, abs=1e-12), key
    assert report.num_annotations == sum(len(im.boxes) for im in images)


def test_perfect_detector_gets_ap_one(tmp_path):
    names = ["cat", "dog"]
    images = [
        _image(tmp_path, 1, [[10, 10, 60, 60], [100, 100, 150, 180]], [0, 1]),
        _image(tmp_path, 2, [[5, 5, 40, 90]], [1]),
    ]
    ds = _dataset(images, names)
    rep = evaluate(_Scripted(_perfect(images, names), names), ds)
    assert rep.map == pytest.approx(1.0, abs=1e-9)
    assert rep.map50 == pytest.approx(1.0, abs=1e-9)
    assert rep.operating["precision"] == pytest.approx(1.0)
    assert rep.operating["recall"] == pytest.approx(1.0)
    assert rep.operating["fn"] == 0


def test_shifted_box_has_known_ap(tmp_path):
    # Shift 20 px of a 100x100 box: IoU = 8000 / 12000 = 0.667, so it matches at
    # thresholds 0.50, 0.55, 0.60, 0.65 only: AP = 4/10. A box format mix-up breaks this.
    names = ["cat"]
    images = [_image(tmp_path, 1, [[0, 0, 100, 100]], [0])]
    answers = {1: Detections([[20, 0, 120, 100]], [0.9], [0], names)}
    rep = evaluate(_Scripted(answers, names), _dataset(images, names))
    assert rep.map == pytest.approx(0.4, abs=1e-9)
    assert rep.map50 == pytest.approx(1.0, abs=1e-9)
    assert rep.metrics["AP75"] == pytest.approx(0.0, abs=1e-9)
    assert rep.operating["tp"] == 1  # 0.667 >= 0.5 at the operating point


def test_classes_match_by_name_not_index(tmp_path):
    names = ["cat", "dog", "bird"]
    images = [_image(tmp_path, 1, [[10, 10, 60, 60]], [2])]  # a bird
    det_names = ["bird", "cat", "dog"]  # detector ids are in another order
    answers = {1: Detections([[10, 10, 60, 60]], [0.9], [0], det_names)}
    rep = evaluate(_Scripted(answers, det_names), _dataset(images, names))
    assert rep.per_class["bird"]["ap"] == pytest.approx(1.0, abs=1e-9)
    assert rep.per_class["bird"]["tp"] == 1
    assert rep.per_class["cat"]["ap"] is None
    assert rep.per_class["cat"]["fp"] == 0


def test_synonyms_and_spelling_match_both_ways(tmp_path):
    names = ["aeroplane", "Dining Table", "tvmonitor", "couch"]
    images = [_image(tmp_path, 1, [[10, 10, 60, 60], [70, 70, 120, 120]], [0, 1])]
    det_names = ["airplane", "dining_table", "tv", "sofa"]  # old and new spellings, mixed
    answers = {
        1: Detections(
            [[10, 10, 60, 60], [70, 70, 120, 120]], [0.9, 0.8], [0, 1], det_names
        )
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing missing, so no warning
        rep = evaluate(_Scripted(answers, det_names), _dataset(images, names))
    assert rep.per_class["aeroplane"]["tp"] == 1
    assert rep.per_class["Dining Table"]["tp"] == 1
    assert rep.missing_classes == []
    assert rep.ignored_detections == 0


def test_class_map_renames_and_unknown_names_raise(tmp_path):
    names = ["car"]
    images = [_image(tmp_path, 1, [[10, 10, 60, 60]], [0])]
    det_names = ["car_v2"]
    answers = {1: Detections([[10, 10, 60, 60]], [0.9], [0], det_names)}
    ds = _dataset(images, names)
    rep = evaluate(_Scripted(answers, det_names), ds, class_map={"car_v2": "car"})
    assert rep.per_class["car"]["tp"] == 1
    with pytest.raises(ValueError, match="not a dataset class"):
        evaluate(_Scripted(answers, det_names), ds, class_map={"car_v2": "truck"})
    with pytest.raises(ValueError, match="not detector classes"):
        evaluate(_Scripted(answers, det_names), ds, class_map={"nope": "car"})


def test_missing_and_extra_classes(tmp_path):
    names = ["cat", "dog", "bird"]
    images = [_image(tmp_path, 1, [[10, 10, 60, 60]], [0])]
    det_names = ["cat", "truck"]  # no dog or bird; truck is not in the dataset
    answers = {
        1: Detections(
            [[10, 10, 60, 60], [70, 70, 90, 90], [100, 100, 120, 120]],
            [0.9, 0.8, 0.7],
            [0, 1, 1],
            det_names,
        )
    }
    with pytest.warns(UserWarning, match="zero AP"):
        rep = evaluate(_Scripted(answers, det_names), _dataset(images, names))
    assert rep.missing_classes == ["dog", "bird"]
    assert rep.ignored_detections == 2
    assert rep.per_class["dog"]["ap"] is None


def test_no_class_in_common_raises(tmp_path):
    images = [_image(tmp_path, 1, [[10, 10, 60, 60]], [0])]
    answers = {1: Detections([[10, 10, 60, 60]], [0.9], [0], ["zebra"])}
    with pytest.raises(ValueError, match="no class in common.*zebra.*cat"):
        evaluate(_Scripted(answers, ["zebra"]), _dataset(images, ["cat"]))


def test_tp_fp_fn_and_crowd_by_hand(tmp_path):
    names = ["cat"]
    # A and B are real objects, C is a crowd box. The detections below are scored
    # highest first: d1 matches A (TP); d2 repeats A (FP); d3 lies inside the crowd
    # box (ignored); d4 hits nothing (FP); d5 sits on the crowd box itself (ignored, a
    # crowd box is never a TP); d6 is below the 0.5 operating point.
    images = [_image(tmp_path, 1, [[10, 10, 60, 60], [100, 100, 180, 180], [10, 120, 60, 170]],
                     [0, 0, 0], [False, True, False])]
    answers = {
        1: Detections(
            [[10, 10, 60, 60], [11, 11, 61, 61], [110, 110, 130, 130], [150, 20, 190, 60],
             [100, 100, 180, 180], [10, 10, 60, 60]],
            [0.9, 0.8, 0.7, 0.6, 0.55, 0.3],
            [0, 0, 0, 0, 0, 0],
            names,
        )
    }
    rep = evaluate(_Scripted(answers, names), _dataset(images, names))
    op = rep.operating
    assert (op["tp"], op["fp"], op["fn"]) == (1, 2, 1)
    assert op["precision"] == pytest.approx(1 / 3)
    assert op["recall"] == pytest.approx(1 / 2)  # crowd box is not counted in the denominator
    assert op["f1"] == pytest.approx(0.4)
    row = rep.per_class["cat"]
    assert (row["tp"], row["fp"], row["fn"], row["gt"]) == (1, 2, 1, 2)


def test_match_status_per_detection(tmp_path):
    gt_boxes = np.array([[10, 10, 60, 60], [100, 100, 180, 180]], dtype=np.float64)
    status = accuracy._match_image(
        gt_boxes,
        np.array([0, 0]),
        np.array([False, True]),
        np.array([[10, 10, 60, 60], [11, 11, 61, 61], [110, 110, 130, 130]], dtype=np.float64),
        np.array([0, 0, 0]),
        np.array([0.9, 0.8, 0.7]),
    )
    assert status.tolist() == [accuracy._TP, accuracy._FP, accuracy._IGNORED]


def test_auroc_by_hand_with_ties():
    # pairs: 0.8>0.5, 0.8>0.2, 0.5=0.5 (half), 0.5>0.2 -> 3.5 / 4
    assert accuracy._auroc([0.8, 0.5], [0.5, 0.2]) == pytest.approx(0.875)
    assert accuracy._auroc([0.9, 0.7], [0.1, 0.2]) == pytest.approx(1.0)
    assert accuracy._auroc([0.5], [0.5]) == pytest.approx(0.5)
    assert accuracy._auroc([], [0.1]) is None
    assert accuracy._auroc([0.1], []) is None


def test_disagreement_section_by_hand(tmp_path):
    names = ["cat"]
    images = [_image(tmp_path, 1, [[10, 10, 60, 60], [100, 100, 180, 180], [10, 120, 60, 170]],
                     [0, 0, 0], [False, True, False])]
    answers = {
        1: Detections(
            [[10, 10, 60, 60], [11, 11, 61, 61], [110, 110, 130, 130], [150, 20, 190, 60],
             [100, 100, 180, 180], [10, 10, 60, 60]],
            [0.9, 0.8, 0.7, 0.6, 0.55, 0.3],
            [0, 0, 0, 0, 0, 0],
            names,
            disagreement=[0.2, 0.9, 0.5, 0.1, 0.4, 0.0],
        )
    }
    rep = evaluate(_Scripted(answers, names), _dataset(images, names))
    dis = rep.disagreement
    assert dis["tp"] == 1 and dis["fp"] == 2
    # FP disagreement [0.9, 0.1] against TP [0.2]: 1 win and 1 loss
    assert dis["auroc_disagreement"] == pytest.approx(0.5)
    # FP confidence drops [0.2, 0.4] against TP [0.1]: both wins
    assert dis["auroc_confidence"] == pytest.approx(1.0)


def test_disagreement_absent_or_single_kind(tmp_path):
    names = ["cat"]
    images = [_image(tmp_path, 1, [[10, 10, 60, 60]], [0])]
    plain = {1: Detections([[10, 10, 60, 60]], [0.9], [0], names)}
    assert evaluate(_Scripted(plain, names), _dataset(images, names)).disagreement is None
    only_tp = {1: Detections([[10, 10, 60, 60]], [0.9], [0], names, disagreement=[0.3])}
    dis = evaluate(_Scripted(only_tp, names), _dataset(images, names)).disagreement
    assert dis["fp"] == 0 and dis["auroc_disagreement"] is None
    assert dis["auroc_confidence"] is None


def test_predictions_round_trip_is_exact(tmp_path):
    names = ["cat", "dog"]
    rng = np.random.default_rng(1)
    images = [
        _image(tmp_path, i, rng.uniform(0, 100, (3, 4)).round(), rng.integers(0, 2, 3))
        for i in (1, 2, 3)
    ]
    for im in images:
        im.boxes[:, 2:] = im.boxes[:, :2] + 30  # valid xyxy
    det_names = ["cat", "dog", "truck"]  # truck is not a dataset class and gets dropped
    answers = {}
    for im in images:
        n = 4
        boxes = (im.boxes[[0, 1, 2, 0]] + rng.normal(0, 3, (n, 4))).astype(np.float32)
        answers[im.id] = Detections(
            boxes,
            rng.uniform(0.01, 1, n).astype(np.float32),
            np.array([0, 1, 0, 2]),
            det_names,
            disagreement=rng.uniform(0, 1, n).astype(np.float32),
        )
    answers[3] = Detections.empty(det_names)  # an image with no detections
    ds = _dataset(images, names)
    report = evaluate(_Scripted(answers, det_names), ds, name="cand")
    path = tmp_path / "preds.json"
    report.save_predictions(path)
    again = evaluate_predictions(path, ds)
    assert again.metrics == report.metrics
    assert again.per_class == report.per_class
    assert again.operating == report.operating
    assert again.errors == report.errors
    assert again.disagreement == report.disagreement
    assert again.ignored_detections == report.ignored_detections == 2
    assert again.summary() == report.summary()
    doc = json.loads(path.read_text())
    assert doc["format"] == "odii-predictions" and doc["version"] == 1


def test_predictions_file_rejects_other_datasets_and_formats(tmp_path):
    names = ["cat"]
    images = [_image(tmp_path, 1, [[10, 10, 60, 60]], [0])]
    ds = _dataset(images, names)
    report = evaluate(_Scripted(_perfect(images, names), names), ds)
    path = tmp_path / "preds.json"
    report.save_predictions(path)
    changed = [_image(tmp_path, 1, [[10, 10, 61, 60]], [0])]
    with pytest.raises(ValueError, match="different dataset"):
        evaluate_predictions(path, _dataset(changed, names))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"format": "other", "version": 1, "images": []}))
    with pytest.raises(ValueError, match="odii-predictions"):
        evaluate_predictions(bad, ds)


def test_wrong_image_size_names_the_file(tmp_path):
    names = ["cat"]
    _image(tmp_path, 9, [[10, 10, 60, 60]], [0], size=(120, 100))  # 120 wide, 100 high on disk
    ds = _dataset([_image(tmp_path, 9, [[10, 10, 60, 60]], [0], write=False)], names)
    answers = {9: Detections([[10, 10, 60, 60]], [0.9], [0], names)}
    with pytest.raises(ValueError, match="img_9.png.*120x100.*200x200"):
        evaluate(_Scripted(answers, names), ds)


def test_plain_callable_gets_one_image_at_a_time(tmp_path):
    names = ["cat"]
    images = [_image(tmp_path, i, [[10, 10, 60, 60]], [0]) for i in (1, 2, 3)]
    seen = []

    def detector(image, conf, iou):
        seen.append((conf, iou))
        return Detections([[10, 10, 60, 60]], [0.9], [0], names)

    rep = evaluate(detector, _dataset(images, names), conf=0.01, iou=0.5)
    assert len(seen) == 3 and set(seen) == {(0.01, 0.5)}
    assert rep.map == pytest.approx(1.0, abs=1e-9)


def test_batches_are_chunked_and_progress_reported(tmp_path):
    names = ["cat"]
    images = [_image(tmp_path, i, [[10, 10, 60, 60]], [0]) for i in range(1, 6)]
    det = _Scripted(_perfect(images, names), names)
    progress = []
    evaluate(det, _dataset(images, names), batch_size=2, progress=lambda d, t: progress.append((d, t)))
    assert det.batch_sizes == [2, 2, 1]
    assert progress == [(2, 5), (4, 5), (5, 5)]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"conf": 0.6, "operating_conf": 0.5},
        {"iou": 0.0},
        {"batch_size": 0},
        {"conf": -0.1},
    ],
)
def test_bad_settings_are_rejected(tmp_path, kwargs):
    names = ["cat"]
    images = [_image(tmp_path, 1, [[10, 10, 60, 60]], [0])]
    with pytest.raises(ValueError):
        evaluate(_Scripted({}, names), _dataset(images, names), **kwargs)


def test_tiled_and_tta_stubs_produce_disagreement(tmp_path):
    names = ["blob"]
    boxes = [[50, 60, 120, 150]]
    images = [_image(tmp_path, 1, boxes, [0])]
    img = cv2.imread(str(images[0].path))
    img[60:150, 50:120, :] = 255  # the object is a bright blob
    cv2.imwrite(str(images[0].path), img)

    class Blob:
        class_names = names
        conf = 0.5
        iou = 0.45

        def __call__(self, image, conf=None, iou=None, batch_size=8):
            if isinstance(image, (list, tuple)):
                return [self(im) for im in image]
            ys, xs = np.where(image[:, :, 0] > 200)
            if len(xs) == 0:
                return Detections.empty(names)
            return Detections(
                [[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], [0.9], [0], names
            )

    ds = _dataset(images, names)
    for wrapped in (odii.tiled(Blob()), odii.tta(Blob())):
        rep = evaluate(wrapped, ds)
        assert rep.map == pytest.approx(1.0, abs=1e-6)
        assert rep.disagreement is not None
        assert set(rep.disagreement) >= {"tp", "fp", "auroc_disagreement", "auroc_confidence"}


def test_missing_hotcoco_gives_install_hint(tmp_path, monkeypatch):
    names = ["cat"]
    images = [_image(tmp_path, 1, [[10, 10, 60, 60]], [0])]
    monkeypatch.setitem(sys.modules, "hotcoco", None)
    with pytest.raises(ImportError, match=re.escape('pip install "pyodii[eval]"')):
        evaluate(_Scripted(_perfect(images, names), names), _dataset(images, names))


def test_evaluate_prints_nothing(tmp_path, capsys):
    names = ["cat"]
    images = [_image(tmp_path, 1, [[10, 10, 60, 60]], [0])]
    rep = evaluate(_Scripted(_perfect(images, names), names), _dataset(images, names))
    captured = capsys.readouterr()
    assert captured.out == ""
    rep.to_json()
    rep.to_markdown()
    assert captured.out == ""


def test_summary_is_plain_json_and_markdown_has_headline(tmp_path):
    names = ["cat"]
    images = [_image(tmp_path, 1, [[10, 10, 60, 60]], [0])]
    rep = evaluate(_Scripted(_perfect(images, names), names), _dataset(images, names))
    doc = json.loads(rep.to_json())
    assert doc["metrics"]["AP"] == pytest.approx(1.0, abs=1e-9)
    assert "| AP | 100.0 |" in rep.to_markdown()


def test_compare_with_itself_is_zero_and_not_significant(tmp_path):
    names = ["cat"]
    images = [_image(tmp_path, i, [[10, 10, 60, 60]], [0]) for i in range(1, 6)]
    ds = _dataset(images, names)
    rep = evaluate(_Scripted(_perfect(images, names), names), ds)
    cmp = rep.compare(rep, n_bootstrap=100, seed=0)
    # metrics undefined on this data (APl, ARl) give None; everything else 0
    assert cmp.deltas["AP"] == pytest.approx(0.0, abs=1e-12)
    assert all(d is None or d == pytest.approx(0.0, abs=1e-12) for d in cmp.deltas.values())
    assert cmp.significant("AP") is False
    cmp.assert_no_regression()


def test_clearly_worse_detector_is_significant(tmp_path):
    names = ["cat"]
    images = [
        _image(tmp_path, i, [[10, 10, 60, 60], [100, 100, 160, 160]], [0, 0]) for i in range(1, 41)
    ]
    ds = _dataset(images, names)
    good = evaluate(_Scripted(_perfect(images, names), names), ds, name="good")
    half = {
        im.id: Detections(im.boxes[:1], np.array([0.9]), im.class_ids[:1], names) for im in images
    }
    bad = evaluate(_Scripted(half, names), ds, name="bad")
    cmp = bad.compare(good, n_bootstrap=300, seed=0)
    assert cmp.deltas["AP"] < -0.3
    assert cmp.significant("AP") is True
    with pytest.raises(AssertionError, match="AP dropped"):
        cmp.assert_no_regression(max_ap_drop=0.01)
    assert "no clear difference" not in cmp.to_markdown()


def test_compare_rejects_different_datasets(tmp_path):
    names = ["cat"]
    a = [_image(tmp_path, 1, [[10, 10, 60, 60]], [0])]
    b = [_image(tmp_path, 1, [[10, 10, 62, 60]], [0], write=False)]
    ra = evaluate(_Scripted(_perfect(a, names), names), _dataset(a, names))
    rb = evaluate(_Scripted(_perfect(b, names), names), _dataset(b, names))
    with pytest.raises(ValueError, match="different datasets"):
        rb.compare(ra, n_bootstrap=0)


def test_accuracy_import_is_torch_free():
    code = (
        "import sys; import odii.eval.accuracy; "
        "sys.exit(int('torch' in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_detector_without_class_names_uses_ids_with_warning(tmp_path):
    names = ["cat", "dog"]
    images = [_image(tmp_path, 1, [[10, 10, 60, 60]], [1])]

    def detector(image, conf, iou):  # no class_names anywhere: ids are dataset indices
        return Detections([[10, 10, 60, 60]], [0.9], [1])

    with pytest.warns(UserWarning, match="class ids"):
        rep = evaluate(detector, _dataset(images, names))
    assert rep.per_class["dog"]["tp"] == 1

    def bad(image, conf, iou):
        return Detections([[10, 10, 60, 60]], [0.9], [5])

    with pytest.warns(UserWarning), pytest.raises(ValueError, match="outside the dataset"):
        evaluate(bad, _dataset(images, names))


def test_detector_with_no_detections_scores_zero(tmp_path):
    names = ["cat"]
    images = [_image(tmp_path, 1, [[10, 10, 60, 60]], [0])]
    rep = evaluate(_Scripted({}, names), _dataset(images, names))
    assert rep.map == 0.0
    assert rep.operating["tp"] == 0 and rep.operating["fn"] == 1
    assert rep.operating["precision"] is None
    assert rep.operating["recall"] == 0.0
    assert rep.per_class["cat"]["precision"] is None
    assert "| AP | 0.0 |" in rep.to_markdown()


def test_rescoring_below_the_saved_conf_is_rejected(tmp_path):
    images = [_image(tmp_path, 1, [[10, 10, 60, 60]], [0])]
    ds = _dataset(images, ["cat"])
    det = _Scripted(_perfect(images, ["cat"]), ["cat"])
    evaluate(det, ds, conf=0.3).save_predictions(tmp_path / "p.json")
    assert evaluate_predictions(tmp_path / "p.json", ds, operating_conf=0.3).operating["tp"] == 1
    with pytest.raises(ValueError, match="saved with conf=0.3"):
        evaluate_predictions(tmp_path / "p.json", ds, operating_conf=0.2)


def test_markdown_names_errors_in_plain_words_and_has_no_negative_zero(tmp_path):
    images = [_image(tmp_path, 1, [[10, 10, 60, 60]], [0])]
    ds = _dataset(images, ["cat"])
    report = evaluate(_Scripted(_perfect(images, ["cat"]), ["cat"]), ds)
    text = report.to_markdown()
    assert "Missed object" in text and "AP50 points" in text and "Bkg" not in text
    comparison = report.compare(report, n_bootstrap=0)
    comparison.deltas["AP"] = -1e-9
    assert "-0.0" not in comparison.to_markdown()
