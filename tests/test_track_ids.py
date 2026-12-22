"""``Detections.track_ids``: validation, selection, serialisation and drawing."""

from __future__ import annotations

import csv
import hashlib
import json

import numpy as np
import pytest

from odii.detections import Detections, _track_color
from odii.enhancers.shadow import _snapshot
from odii.io.exports import export_coco_json, export_csv
from odii.post.filters import ClassFilter, SizeFilter, ZoneFilter, apply_per_class_conf

# boxes differ in size, score, class and position, so a filter can pick any one of them
BOXES = [[10, 40, 30, 60], [50, 40, 110, 100], [120, 40, 130, 50]]


PLAIN_PLOT_SHA256 = "513b4199230f4c90d41fcd7d0e11265385a66a67c948a2e2013a61189dfe18f1"


def _dets(ids=(7, 3, 11)):
    return Detections(BOXES, [0.9, 0.4, 0.6], [0, 1, 0], ["car", "dog"], track_ids=ids)


def _assert_aligned(out, expected_ids):
    lookup = {7: 0, 3: 1, 11: 2}
    assert out.track_ids.tolist() == expected_ids
    assert out.track_ids.dtype == np.int64
    np.testing.assert_array_equal(out.xyxy, np.float32([BOXES[lookup[i]] for i in expected_ids]).reshape(-1, 4))


def test_field_is_optional_and_positional_construction_still_works():
    d = Detections(BOXES, [0.9, 0.4, 0.6], [0, 1, 0], ["car", "dog"], [0.1, 0.2, 0.3], None, {"k": 1})
    assert d.track_ids is None and d.meta == {"k": 1}
    assert d[1].track_ids is None
    assert _dets(np.array([1, 2, 3], np.int32)).track_ids.dtype == np.int64
    with pytest.raises(ValueError, match="track_ids"):
        _dets([1, 2])


@pytest.mark.parametrize(
    "select, expected",
    [
        (lambda d: d[np.array([True, False, True])], [7, 11]),
        (lambda d: d[np.array([2, 0])], [11, 7]),
        (lambda d: d[1:], [3, 11]),
        (lambda d: d[1], [3]),
        (lambda d: d[np.int64(2)], [11]),
        (lambda d: d.filter(min_score=0.5), [7, 11]),
        (lambda d: d.filter(classes=["dog"]), [3]),
        (lambda d: d.filter(min_area=200, max_area=1000), [7]),
        (lambda d: d.filter(zones=[[(115, 30), (140, 30), (140, 60), (115, 60)]]), [11]),
        (lambda d: d.uncertain(0.3, 0.7), [3, 11]),
        (lambda d: apply_per_class_conf(d, {"car": 0.8, "*": 0.1}), [7, 3]),
        (lambda d: ClassFilter(exclude_classes=["dog"])(d), [7, 11]),
        (lambda d: SizeFilter(min_width=15)(d), [7, 3]),
        (lambda d: ZoneFilter([])(d), []),
    ],
)
def test_selection_keeps_ids_with_their_boxes(select, expected):
    _assert_aligned(select(_dets()), expected)


def test_shadow_snapshot_copies_ids():
    d = _dets()
    snap = _snapshot(d)
    d.track_ids[0] = 99
    assert snap.track_ids.tolist() == [7, 3, 11]
    assert _snapshot(_dets(None)).track_ids is None


def test_dict_coco_and_csv_only_mention_ids_when_set(tmp_path):
    plain, tracked = _dets(None), _dets()
    assert set(plain.to_dict()) == {"boxes", "scores", "class_ids", "class_names"}
    assert tracked.to_dict()["track_ids"] == [7, 3, 11]
    json.dumps(tracked.to_dict())

    assert all("track_id" not in a for a in plain.to_coco())
    assert [a["track_id"] for a in tracked.to_coco()] == [7, 3, 11]
    out = export_coco_json([("a", (200, 200), tracked)], tmp_path / "c.json")
    assert [a["track_id"] for a in json.loads(out.read_text())["annotations"]] == [7, 3, 11]

    assert plain.to_csv().splitlines()[0] == "x1,y1,x2,y2,score,class_id,class_name"
    assert [r["track_id"] for r in csv.DictReader(tracked.to_csv().splitlines())] == ["7", "3", "11"]
    assert tracked.to_yolo((200, 200)) == plain.to_yolo((200, 200))


def test_export_csv_column_and_blanks(tmp_path):
    one = Detections([[1, 2, 3, 4]], [0.5], [0], ["car"])
    path = export_csv([("a.jpg", (10, 10), one)], tmp_path / "plain.csv")
    assert path.read_bytes() == (
        b"source,x1,y1,x2,y2,score,class_id,class_name\na.jpg,1.0,2.0,3.0,4.0,0.5,0,car\n"
    )

    tracked = Detections([[1, 2, 3, 4]], [0.5], [0], ["car"], track_ids=[5])
    # a generator must survive the look-ahead for IDs
    items = (("a.jpg", (10, 10), one), ("b.jpg", (10, 10), tracked))
    path = export_csv(iter(items), tmp_path / "mixed.csv")
    rows = list(csv.DictReader(path.read_text().splitlines()))
    assert [(r["source"], r["track_id"]) for r in rows] == [("a.jpg", ""), ("b.jpg", "5")]


def test_plot_without_ids_is_pixel_identical_to_before():
    img = np.full((200, 200, 3), 30, np.uint8)
    out = _dets(None).plot(img)
    # digest of the output of the drawing code as it was before track_ids existed
    assert hashlib.sha256(out.tobytes()).hexdigest() == PLAIN_PLOT_SHA256


def test_plot_with_ids_labels_and_colours(monkeypatch):
    import cv2

    img = np.zeros((200, 200, 3), np.uint8)
    labels = []
    real = cv2.putText
    monkeypatch.setattr(cv2, "putText", lambda *a: labels.append(a[1]) or real(*a))
    out = _dets().plot(img)
    assert labels == ["#7 car: 0.90", "#3 dog: 0.40", "#11 car: 0.60"]
    for box, tid in zip(BOXES, (7, 3, 11)):
        x1, _, x2, y2 = box
        assert tuple(out[y2, (x1 + x2) // 2]) == _track_color(tid)
    assert not img.any()


def test_track_colours_are_stable_and_distinct_for_neighbours():
    assert _track_color(5) == _track_color(5)
    colors = np.array([_track_color(i) for i in range(1, 200)], dtype=int)
    assert np.abs(np.diff(colors, axis=0)).max(axis=1).min() > 100
    assert len({_track_color(i) for i in range(1, 21)}) == 20


def test_to_supervision_passes_ids():
    pytest.importorskip("supervision")
    assert _dets().to_supervision().tracker_id.tolist() == [7, 3, 11]
    assert _dets(None).to_supervision().tracker_id is None


def test_to_supervision_forwards_tracker_id_argument(monkeypatch):
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "supervision", SimpleNamespace(Detections=SimpleNamespace))
    assert _dets().to_supervision().tracker_id.tolist() == [7, 3, 11]
    assert _dets(None).to_supervision().tracker_id is None
