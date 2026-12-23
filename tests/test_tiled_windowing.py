"""Percentile Windowing in tiled() and tta() uses the limits of the full frame."""

from __future__ import annotations

import numpy as np
import pytest

import odii
from odii import Pipeline
from odii.post import YoloNMS
from odii.pre import Letterbox, ROICrop, Windowing
from odii.stages import ModelStage


class _RecordingLetterbox(Letterbox):
    """Letterbox that keeps a copy of every image it is given."""

    def __init__(self):
        super().__init__(640)
        self.seen: list[np.ndarray] = []

    def pre_batch(self, images, device=None):
        images = list(images)
        self.seen += [np.array(im, copy=True) for im in images]
        return super().pre_batch(images, device)


class _EmptyModel(ModelStage):
    is_torch = False

    def __init__(self):
        super().__init__(input_format="rgb_float01_nchw", output_format="yolo_xywh_obj_cls")

    def __call__(self, x):
        return np.zeros((x.shape[0], 1, 6), np.float32)


def _pipe(pre_hooks):
    pre = _RecordingLetterbox()
    pipe = Pipeline(pre, _EmptyModel(), YoloNMS(), class_names=["obj"], pre_hooks=pre_hooks)
    return pipe, pre


def _frame():
    """Flat noise everywhere, and a bright block only over the right-hand tile."""
    rng = np.random.default_rng(0)
    img = rng.integers(900, 1100, size=(640, 1152), dtype=np.uint16)
    img[100:400, 800:1000] = 40000
    return img


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("wrap", [
    lambda p: odii.tiled(p, tile_size=640, overlap=0.2),
    lambda p: odii.tta(p, flips=(), scales=(1.0,)),
])
def test_views_see_the_full_frame_windowing(wrap, batch):
    frame = _frame()
    pipe, pre = _pipe([Windowing()])
    full = Windowing()(frame)
    # the flat left tile is dark under the full-frame limits, so the test can tell them apart
    assert full[:, :640].max() < 10
    # tiles at x = 0 and x = 512 (two 640x640 tiles), plus the full frame
    regions = [full, full[:, :640], full[:, 512:]]
    det = wrap(pipe)
    if batch:
        det([frame, frame])
    else:
        det(frame)
    assert pre.seen
    for seen in pre.seen:
        assert any(np.array_equal(seen, r) for r in regions)


def test_tiled_percentiles_come_from_the_roi_crop():
    frame = _frame()
    pipe, pre = _pipe([ROICrop((0, 0, 640, 640)), Windowing()])
    odii.tiled(pipe, tile_size=640)(frame)
    assert len(pre.seen) == 1
    np.testing.assert_array_equal(pre.seen[0], Windowing()(frame[:640, :640]))
