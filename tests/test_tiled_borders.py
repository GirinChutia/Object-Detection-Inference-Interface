"""Tests for dropping tile-border fragments in odii.tiled (drop_cut_boxes)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

import odii
from odii.detections import Detections

NAMES = ["defect", "scratch"]
MERGES = ["wbf", "nms", "soft_nms", "diou_nms"]
VERT_SHAPE = (640, 1152)  # (h, w): two tiles side by side, tile 640x640
HORIZ_SHAPE = (1152, 640)  # (h, w): two tiles stacked, tile 640x640


class _OracleStub:
    """Returns the visible bright region of each tile.

    A region with the object's full size is a whole view and gets ``whole``;
    a smaller region is a fragment and gets ``fragment``. Channel ``c`` holds class ``c``.
    """

    def __init__(self, sizes, whole=0.9, fragment=0.9, skip_whole=()):
        self.class_names = list(NAMES)
        self.conf = 0.5
        self.iou = 0.45
        self.sizes = dict(sizes)  # class id -> (h, w) of the full object
        self.whole = whole
        self.fragment = fragment
        self.skip_whole = set(skip_whole)

    def __call__(self, image, conf=None, iou=None, batch_size=8):
        if isinstance(image, (list, tuple)):
            return [self._detect(im, conf) for im in image]
        return self._detect(image, conf)

    def _detect(self, im, conf):
        boxes, scores, ids = [], [], []
        for cid, (oh, ow) in self.sizes.items():
            mask = (im[:, :, cid] > 200).astype(np.uint8)
            n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for k in range(1, n):
                x, y, bw, bh = (int(v) for v in stats[k, :4])
                whole = (bh, bw) == (oh, ow)
                if whole and cid in self.skip_whole:
                    continue
                score = self.whole if whole else self.fragment
                if conf is not None and score < conf:
                    continue
                boxes.append([x, y, x + bw, y + bh])
                scores.append(score)
                ids.append(cid)
        if not boxes:
            return Detections.empty(self.class_names)
        return Detections(boxes, scores, ids, self.class_names)


def _scene(objects, shape=VERT_SHAPE):
    """``objects`` is a list of ``(x1, y1, x2, y2, class_id)``."""
    img = np.zeros((*shape, 3), np.uint8)
    for x1, y1, x2, y2, cid in objects:
        img[y1:y2, x1:x2, cid] = 255
    return img


def _run(stub, img, conf=0.5, merge="wbf", full_image=True, **kwargs):
    tp = odii.tiled(
        stub,
        tile_size=640,
        overlap=0.2,
        full_image=full_image,
        merge=merge,
        **kwargs,
    )
    return tp(img, conf=conf)


def _assert_one_box(dets, box, atol=1.0):
    assert len(dets) == 1, dets.xyxy
    np.testing.assert_allclose(dets.xyxy[0], box, atol=atol)


# 100x60 object at x=600 is a 40px fragment in tile 0 and whole in tile 1.
# At x=560 it is an 80px fragment.
VERT_SIZES = {0: (60, 100)}


@pytest.mark.parametrize("merge", MERGES)
@pytest.mark.parametrize("full_image", [True, False])
@pytest.mark.parametrize("frag_score", [0.8, 0.95])
@pytest.mark.parametrize("x1", [600, 560])
def test_vertical_border_fragment_dropped(merge, full_image, frag_score, x1):
    box = (x1, 300, x1 + 100, 360)
    img = _scene([(*box, 0)])
    stub = _OracleStub(VERT_SIZES, whole=0.9, fragment=frag_score)
    dets = _run(stub, img, merge=merge, full_image=full_image)
    _assert_one_box(dets, box)


@pytest.mark.parametrize("merge", MERGES)
@pytest.mark.parametrize("full_image", [True, False])
def test_horizontal_border_fragment_dropped(merge, full_image):
    box = (300, 600, 360, 700)  # 60 wide, 100 tall: cut by the y=640 border
    img = _scene([(*box, 0)], shape=HORIZ_SHAPE)
    stub = _OracleStub({0: (100, 60)}, whole=0.9, fragment=0.95)
    dets = _run(stub, img, merge=merge, full_image=full_image)
    _assert_one_box(dets, box)


def test_drop_cut_boxes_false_keeps_old_double_box():
    img = _scene([(600, 300, 700, 360, 0)])
    stub = _OracleStub(VERT_SIZES, whole=0.9, fragment=0.8)
    dets = _run(stub, img, full_image=False, drop_cut_boxes=False)
    assert len(dets) == 2
    x1s = sorted(float(b[0]) for b in dets.xyxy)
    x2s = sorted(float(b[2]) for b in dets.xyxy)
    np.testing.assert_allclose(x1s, [600, 600], atol=1.0)
    np.testing.assert_allclose(x2s, [640, 700], atol=1.0)


@pytest.mark.parametrize("full_image", [True, False])
def test_real_image_edge_does_not_count_as_a_cut(full_image):
    # Both views touch the bottom of the image. The whole one must still count as whole,
    # or it could not replace the fragment.
    box = (600, 580, 700, 640)
    dets = _run(_OracleStub({0: (60, 100)}, whole=0.9, fragment=0.95), _scene([(*box, 0)]),
                full_image=full_image)
    _assert_one_box(dets, box)


def test_object_larger_than_overlap_kept_as_fragments():
    img = _scene([(400, 300, 700, 360, 0)])
    stub = _OracleStub({0: (60, 300)}, whole=0.9, fragment=0.9)
    dets = _run(stub, img, full_image=False)
    assert len(dets) == 2
    x1s = sorted(float(b[0]) for b in dets.xyxy)
    np.testing.assert_allclose(x1s, [400, 512], atol=1.0)


def test_fragment_kept_when_no_whole_view():
    img = _scene([(600, 300, 700, 360, 0)])
    stub = _OracleStub(VERT_SIZES, whole=0.9, fragment=0.8, skip_whole={0})
    dets = _run(stub, img, full_image=False)
    _assert_one_box(dets, (600, 300, 640, 360))


def test_weak_whole_does_not_remove_strong_fragment():
    img = _scene([(600, 300, 700, 360, 0)])
    stub = _OracleStub(VERT_SIZES, whole=0.2, fragment=0.9)
    dets = _run(stub, img, conf=0.5, full_image=True)
    _assert_one_box(dets, (600, 300, 640, 360))
    assert float(dets.scores[0]) == pytest.approx(0.9, abs=1e-4)


def test_different_classes_never_suppress_each_other():
    # Class 0 has no whole view, so its fragment stays. Class 1 is whole in tile 1,
    # so only its own fragment is dropped.
    img = _scene([(600, 300, 700, 360, 0), (600, 300, 700, 360, 1)])
    stub = _OracleStub(
        {0: (60, 100), 1: (60, 100)}, whole=0.9, fragment=0.9, skip_whole={0}
    )
    dets = _run(stub, img, full_image=True)
    assert len(dets) == 2
    by_class = {int(c): tuple(float(v) for v in b) for c, b in zip(dets.class_ids, dets.xyxy)}
    np.testing.assert_allclose(by_class[0], (600, 300, 640, 360), atol=1.0)
    np.testing.assert_allclose(by_class[1], (600, 300, 700, 360), atol=1.0)


def test_same_tile_different_object_does_not_suppress():
    img = _scene([(600, 300, 700, 360, 0), (100, 100, 200, 160, 0)])
    stub = _OracleStub(VERT_SIZES, whole=0.9, fragment=0.9)
    dets = _run(stub, img, full_image=True)
    assert len(dets) == 2
    boxes = sorted(tuple(float(v) for v in b) for b in dets.xyxy)
    np.testing.assert_allclose(boxes[0], (100, 100, 200, 160), atol=1.0)
    np.testing.assert_allclose(boxes[1], (600, 300, 700, 360), atol=1.0)


def test_per_class_conf_dict_decides_which_whole_box_survives():
    img = _scene([(600, 300, 700, 360, 0)])
    stub = _OracleStub(VERT_SIZES, whole=0.9, fragment=0.95)
    # Whole (.9) fails the defect threshold, so it cannot remove the fragment.
    dets = _run(stub, img, conf={"defect": 0.92}, full_image=False)
    _assert_one_box(dets, (600, 300, 640, 360))
    # Whole (.9) passes the threshold and removes the fragment.
    dets = _run(stub, img, conf={"defect": 0.85}, full_image=False)
    _assert_one_box(dets, (600, 300, 700, 360))


@pytest.mark.parametrize("full_image", [True, False])
def test_object_ending_exactly_at_tile_border_is_kept(full_image):
    box = (540, 300, 640, 360)  # right edge sits on the tile 0 border
    img = _scene([(*box, 0)])
    stub = _OracleStub(VERT_SIZES, whole=0.9, fragment=0.9)
    dets = _run(stub, img, full_image=full_image)
    _assert_one_box(dets, box)


def test_drop_cut_boxes_defaults_true_and_validates_type():
    stub = _OracleStub(VERT_SIZES)
    assert odii.tiled(stub).drop_cut_boxes is True
    assert odii.tiled(stub, drop_cut_boxes=False).drop_cut_boxes is False
    for bad in ("yes", 1, 0, None, np.bool_(True)):
        with pytest.raises(TypeError, match="drop_cut_boxes"):
            odii.tiled(stub, drop_cut_boxes=bad)
