"""``merge_iou`` separates the merge threshold of an enhancer from the models' own ``iou``."""

from __future__ import annotations

import numpy as np
import pytest

import odii
from odii.detections import Detections

_NAMES = ["thing"]
# IoU of the two boxes is 0.6
_LEFT = [10.0, 10.0, 110.0, 110.0]
_RIGHT = [35.0, 10.0, 135.0, 110.0]
_IMAGE = np.zeros((200, 200, 3), dtype=np.uint8)
_MERGERS = ["wbf", "nms", "soft_nms", "diou_nms"]


class _Fake:
    """Returns fixed boxes for every image and records the ``iou`` it was called with."""

    class_names = _NAMES

    def __init__(self, *boxes, scores=None):
        self.boxes = boxes
        self.scores = scores or [0.9 - 0.1 * i for i in range(len(boxes))]
        self.ious: list[float] = []

    def __call__(self, image, conf=0.5, iou=0.45, batch_size=8):
        self.ious.append(iou)
        if isinstance(image, (list, tuple)):
            return [self._detections() for _ in image]
        return self._detections()

    def _detections(self):
        return Detections(
            np.array(self.boxes, np.float32), np.array(self.scores, np.float32),
            np.zeros(len(self.boxes), np.int64), list(_NAMES),
        )


def _wrap(kind, **kwargs):
    """A wrapper over fake models that sees both boxes, and the fakes."""
    if kind == "ensemble":
        fakes = [_Fake(_LEFT), _Fake(_RIGHT)]
        return odii.ensemble(fakes, **kwargs), fakes
    fakes = [_Fake(_LEFT, _RIGHT)]
    if kind == "tta":
        return odii.tta(fakes[0], flips=(), **kwargs), fakes
    # one tile covers the whole image
    return odii.tiled(fakes[0], tile_size=640, **kwargs), fakes


def _same(a, b):
    np.testing.assert_array_equal(a.xyxy, b.xyxy)
    np.testing.assert_array_equal(a.scores, b.scores)
    np.testing.assert_array_equal(a.class_ids, b.class_ids)


@pytest.mark.parametrize("merge", _MERGERS)
@pytest.mark.parametrize("kind", ["ensemble", "tta", "tiled"])
@pytest.mark.parametrize("iou", [0.45, 0.7])
def test_no_merge_iou_merges_at_the_call_iou(kind, merge, iou):
    default, _ = _wrap(kind, merge=merge)
    explicit_none, _ = _wrap(kind, merge=merge, merge_iou=None)
    same_as_call, _ = _wrap(kind, merge=merge, merge_iou=iou)
    expected = default(_IMAGE, conf=0.05, iou=iou)
    _same(explicit_none(_IMAGE, conf=0.05, iou=iou), expected)
    _same(same_as_call(_IMAGE, conf=0.05, iou=iou), expected)


@pytest.mark.parametrize("merge", _MERGERS)
@pytest.mark.parametrize("kind", ["ensemble", "tta", "tiled"])
def test_merge_iou_changes_only_the_merge(kind, merge):
    loose, loose_fakes = _wrap(kind, merge=merge, merge_iou=0.3)
    strict, strict_fakes = _wrap(kind, merge=merge, merge_iou=0.9)
    one = loose(_IMAGE, conf=0.05, iou=0.77)
    two = strict(_IMAGE, conf=0.05, iou=0.11)
    if merge == "soft_nms":  # Gaussian soft-NMS has no threshold, so iou never mattered
        _same(one, two)
    else:
        assert (len(one), len(two)) == (1, 2)
    assert {i for f in loose_fakes for i in f.ious} == {0.77}
    assert {i for f in strict_fakes for i in f.ious} == {0.11}


def test_merge_iou_applies_to_batches_and_the_full_image_pass():
    for kind in ("ensemble", "tta", "tiled"):
        det, _ = _wrap(kind, merge_iou=0.9)
        assert [len(d) for d in det([_IMAGE, _IMAGE], conf=0.05)] == [2, 2]
    fake = _Fake(_LEFT, _RIGHT)
    det = odii.tiled(
        fake, tile_size=150, full_image=True, drop_cut_boxes=False, merge="nms", merge_iou=0.9
    )
    found = det(_IMAGE, conf=0.05, iou=0.2)
    assert len(found) > 2  # the copies from other tiles are apart from these
    assert set(fake.ious) == {0.2}


def test_nested_wrappers_keep_their_own_merge_iou():
    def nested(inner, outer):
        fakes = [_Fake(_LEFT), _Fake(_RIGHT)]
        both = odii.ensemble(fakes, merge_iou=inner)
        return odii.tiled(both, tile_size=640, merge_iou=outer), fakes

    for inner, outer, count in ((0.9, 0.3, 1), (0.9, 0.9, 2), (0.3, 0.9, 1)):
        det, fakes = nested(inner, outer)
        assert len(det(_IMAGE, conf=0.05, iou=0.5)) == count, (inner, outer)
        assert {i for f in fakes for i in f.ious} == {0.5}


@pytest.mark.parametrize("kind", ["ensemble", "tta", "tiled"])
@pytest.mark.parametrize(
    ("value", "error"),
    [(True, TypeError), ("0.5", TypeError), (-0.1, ValueError), (1.1, ValueError),
     (float("nan"), ValueError)],
)
def test_merge_iou_is_validated(kind, value, error):
    with pytest.raises(error, match="merge_iou"):
        _wrap(kind, merge_iou=value)


@pytest.mark.parametrize("merge", ["nms", "soft_nms", "diou_nms"])
def test_only_wbf_uses_weights(merge):
    plain = _wrap("ensemble", merge=merge)[0](_IMAGE, conf=0.05)
    weighted = _wrap("ensemble", merge=merge, weights=[5, 1])[0](_IMAGE, conf=0.05)
    _same(weighted, plain)
