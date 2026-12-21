import numpy as np
import pytest

from odii.detections import Detections
from odii.post import (
    ClassFilter,
    SizeFilter,
    ZoneFilter,
    apply_per_class_conf,
    merge_boxes,
    resolve_per_class_conf,
)


def _sample_dets():
    return Detections(
        xyxy=[[10, 10, 30, 30], [50, 50, 150, 150], [200, 200, 210, 250]],
        scores=[0.4, 0.85, 0.65],
        class_ids=[0, 1, 2],
        class_names=["defect", "person", "scratch"],
    )


def test_per_class_conf_and_class_filter():
    d = _sample_dets()
    out = apply_per_class_conf(d, {"defect": 0.3, "*": 0.7})
    assert out.labels() == ["defect", "person"]  # scratch 0.65 < 0.7 dropped
    with pytest.raises(ValueError, match="Unknown class"):
        apply_per_class_conf(d, {"nonexistent": 0.5})

    assert ClassFilter(classes=["person", "scratch"])(d).labels() == ["person", "scratch"]
    assert ClassFilter(exclude_classes=["defect"])(d).labels() == ["person", "scratch"]


def test_resolve_per_class_conf_variants():
    names = ["defect", "person", "scratch"]
    min_c, per_id, fallback = resolve_per_class_conf(0.4, names)
    assert min_c == pytest.approx(0.4)
    assert per_id is None
    assert fallback == pytest.approx(0.4)

    min_c, per_id, fallback = resolve_per_class_conf({"defect": 0.25, 1: 0.6}, names, default=0.5)
    assert min_c == pytest.approx(0.25)
    assert per_id == {0: 0.25, 1: 0.6}
    assert fallback == pytest.approx(0.5)

    min_c, per_id, fallback = resolve_per_class_conf({"defect": 0.8, "*": 0.3}, names)
    assert min_c == pytest.approx(0.3)
    assert per_id == {0: 0.8}
    assert fallback == pytest.approx(0.3)


def test_size_filter_zone_filter_and_detections_filter():
    d = _sample_dets()
    # Areas: 400, 10000, 500; aspect ratios (w/h): 1.0, 1.0, 0.2
    assert len(SizeFilter(min_area=450, max_area=5000)(d)) == 1
    assert SizeFilter(min_aspect=0.5)(d).labels() == ["defect", "person"]
    assert SizeFilter(max_aspect=0.5)(d).labels() == ["scratch"]
    assert SizeFilter(min_width=50)(d).labels() == ["person"]
    assert SizeFilter(max_height=40)(d).labels() == ["defect"]

    poly = [(0, 0), (160, 0), (160, 160), (0, 160)]
    assert ZoneFilter([poly], mode="center")(d).labels() == ["defect", "person"]
    assert ZoneFilter([poly], mode="all")(d).labels() == ["defect", "person"]

    edge_poly = [(140, 140), (180, 140), (180, 180), (140, 180)]
    assert ZoneFilter([edge_poly], mode="any")(d).labels() == ["person"]
    assert ZoneFilter([edge_poly], mode="all")(d).labels() == []
    assert ZoneFilter([edge_poly], mode="center")(d).labels() == []

    with pytest.raises(ValueError, match="mode"):
        ZoneFilter([poly], mode="invalid")

    filtered = d.filter(min_score=0.5, classes=["person", "scratch"], zones=[poly])
    assert filtered.labels() == ["person"]


def test_filters_to_config_and_empty_dets():
    empty = Detections.empty(["a", "b"])
    assert len(apply_per_class_conf(empty, {"a": 0.2})) == 0
    assert len(ClassFilter(classes=["a"])(empty)) == 0
    assert len(SizeFilter(min_area=10)(empty)) == 0
    assert len(ZoneFilter([[(0, 0), (10, 0), (10, 10)]])(empty)) == 0

    assert ClassFilter(classes=["a"], exclude_classes=["b"]).to_config() == {
        "type": "ClassFilter",
        "classes": ["a"],
        "exclude_classes": ["b"],
    }
    assert SizeFilter(min_area=100, max_aspect=2.0).to_config()["min_area"] == 100
    cfg = ZoneFilter([[(0, 0), (10, 0), (10, 10)]], mode="any").to_config()
    assert cfg["mode"] == "any"
    assert len(cfg["polygons"]) == 1


def test_merge_boxes_dispatches_all_methods():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    scores = np.array([0.9, 0.8, 0.7], np.float32)
    cls = np.array([0, 0, 0], np.int64)
    for method in ("nms", "soft_nms", "diou_nms"):
        for agnostic in (False, True):
            idx, sc = merge_boxes(
                boxes, scores, cls, iou_threshold=0.5, method=method, agnostic=agnostic
            )
            assert len(idx) >= 2 and len(idx) == len(sc)
    with pytest.raises(ValueError, match="merger"):
        merge_boxes(boxes, scores, cls, method="unknown")
