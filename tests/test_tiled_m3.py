"""Tests for M3 Task 1: Native Batched Tiled / Sliced Inference (odii.enhancers.tiled)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

import odii
from odii.detections import Detections
from odii.enhancers import TiledPipeline, tiled


class _CoordStubDetector:
    """Emits a box around bright (>200) pixels in each tile/image."""

    def __init__(self, score: float = 0.85, class_id: int = 0):
        self.class_names = ["defect", "scratch"]
        self.conf = 0.5
        self.iou = 0.45
        self.score = score
        self.class_id = class_id
        self.batch_calls: list[tuple[int, int]] = []
        self.single_calls: int = 0
        self.seen_confs: list[float | None] = []
        self.seen_ious: list[float | None] = []
        self.seen_tiles: list[np.ndarray] = []
        self.warmup_calls: list[tuple[int, tuple[int, int] | None]] = []

    def warmup(self, n: int = 2, shape: tuple[int, int] | None = None):
        self.warmup_calls.append((n, shape))
        return self

    def __call__(self, image, conf=None, iou=None, batch_size=8):
        self.seen_confs.append(conf)
        self.seen_ious.append(iou)
        if isinstance(image, (list, tuple)):
            self.batch_calls.append((len(image), batch_size))
            self.seen_tiles.extend(image)
            return [self._detect_one(im) for im in image]
        self.single_calls += 1
        return self._detect_one(image)

    def _detect_one(self, im: np.ndarray) -> Detections:
        ys, xs = np.where(im[:, :, 0] > 200)
        if len(xs) == 0:
            return Detections.empty(self.class_names)
        return Detections(
            [[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]],
            [self.score],
            [self.class_id],
            self.class_names,
        )


def test_tiled_covers_edge_regions_batches_tiles_and_restores_coords():
    img = np.zeros((700, 1000, 3), np.uint8)
    img[620:640, 920:940] = 255  # bright target near bottom-right edge
    stub = _CoordStubDetector()
    tp = odii.tiled(stub, tile_size=400, overlap=0.2, full_image=False, batch_size=4)
    assert isinstance(tp, TiledPipeline)

    dets = tp(img, conf=0.5)
    assert len(dets) == 1 and dets.labels() == ["defect"]
    np.testing.assert_allclose(dets.xyxy[0], [920, 620, 940, 640], atol=2.0)
    assert dets.disagreement is not None
    assert 0.0 <= float(dets.disagreement[0]) <= 1.0
    # Tiles were passed as a list (batched), and inner_conf <= 0.1 was used
    assert len(stub.batch_calls) == 1 and stub.batch_calls[0][0] >= 4
    assert stub.batch_calls[0][1] == 4
    assert stub.seen_confs[0] == pytest.approx(0.1)


def test_tiled_zero_copy_views_and_uniform_tile_shapes():
    img = np.zeros((700, 1000, 3), np.uint8)
    stub = _CoordStubDetector()
    tp = tiled(stub, tile_size=400, overlap=0.2, full_image=False)
    tp(img)
    assert len(stub.seen_tiles) == 6
    assert all(t.shape == (400, 400, 3) for t in stub.seen_tiles)
    assert all(np.shares_memory(t, img) for t in stub.seen_tiles)


def test_tiled_list_input_and_validation():
    stub = _CoordStubDetector()
    img = np.zeros((500, 500, 3), np.uint8)
    tp = odii.tiled(stub, tile_size=300, overlap=0.25, full_image=True)
    assert tp([]) == []
    res = tp([img, img])
    assert len(res) == 2 and all(len(d) == 0 for d in res)

    with pytest.raises(ValueError, match="overlap"):
        odii.tiled(stub, overlap=1.0)
    with pytest.raises(ValueError, match="overlap"):
        odii.tiled(stub, overlap=-0.1)
    with pytest.raises(ValueError, match="tile_size"):
        odii.tiled(stub, tile_size=0)
    with pytest.raises(ValueError, match="tile_size"):
        odii.tiled(stub, tile_size=(400, -10))
    with pytest.raises(ValueError, match="batch_size"):
        odii.tiled(stub, batch_size=0)
    with pytest.raises(ValueError, match="merge"):
        odii.tiled(stub, merge="invalid_merger")
    with pytest.raises(ValueError, match="inner_conf"):
        odii.tiled(stub, inner_conf=1.5)


def test_tiled_small_image_and_rectangular_tile_size():
    img = np.zeros((200, 300, 3), np.uint8)
    img[50:80, 100:140] = 255
    stub = _CoordStubDetector()
    tp = tiled(stub, tile_size=(400, 500), overlap=0.2, full_image=True)
    dets = tp(img, conf=0.5)
    assert len(dets) == 1
    np.testing.assert_allclose(dets.xyxy[0], [100, 50, 140, 80], atol=1.0)
    # Single tile covers the whole image -> no redundant full-image call
    assert stub.batch_calls == [(1, 8)]
    assert stub.single_calls == 0


def test_tiled_full_image_pass_included_and_fuses():
    img = np.zeros((700, 700, 3), np.uint8)
    img[300:340, 300:340] = 255  # in overlap center of 4 tiles + full image
    stub = _CoordStubDetector()
    tp = tiled(stub, tile_size=400, overlap=0.2, full_image=True)
    dets = tp(img, conf=0.5)
    assert stub.batch_calls == [(4, 8)]
    assert stub.single_calls == 1
    assert len(dets) == 1
    np.testing.assert_allclose(dets.xyxy[0], [300, 300, 340, 340], atol=2.0)
    assert dets.disagreement is not None
    assert float(dets.disagreement[0]) == pytest.approx(0.0, abs=1e-4)


def test_tiled_clips_out_of_bounds_boxes():
    class _OobStub:
        conf = 0.5
        iou = 0.45

        def __init__(self):
            self.class_names = ["defect"]

        def __call__(self, image, conf=None, iou=None, batch_size=8):
            items = image if isinstance(image, (list, tuple)) else [image]
            out = [Detections([[-20, -15, 500, 500]], [0.9], [0], self.class_names) for _ in items]
            return out if isinstance(image, (list, tuple)) else out[0]

    img = np.zeros((300, 400, 3), np.uint8)
    dets = tiled(_OobStub(), tile_size=400, full_image=False)(img)
    assert len(dets) == 1
    np.testing.assert_allclose(dets.xyxy[0], [0, 0, 400, 300])


@pytest.mark.parametrize("merge", ["wbf", "nms", "soft_nms", "diou_nms"])
def test_tiled_merge_methods(merge: str):
    img = np.zeros((700, 700, 3), np.uint8)
    img[300:340, 300:340] = 255
    stub = _CoordStubDetector()
    tp = tiled(stub, tile_size=400, overlap=0.2, full_image=True, merge=merge)
    dets = tp(img, conf=0.5)
    assert len(dets) == 1
    np.testing.assert_allclose(dets.xyxy[0], [300, 300, 340, 340], atol=2.0)
    if merge == "wbf":
        assert dets.disagreement is not None
    else:
        assert dets.disagreement is None


def test_tiled_per_class_conf_and_inner_conf_override():
    img = np.zeros((500, 500, 3), np.uint8)
    img[100:120, 100:120] = 255
    stub = _CoordStubDetector(score=0.6, class_id=0)

    # Low per-class conf (0.05) drives eff_inner_conf below 0.1
    tp = tiled(stub, tile_size=300, overlap=0.2, full_image=False)
    dets = tp(img, conf={"defect": 0.05, "scratch": 0.9})
    assert stub.seen_confs[0] == pytest.approx(0.05)
    assert len(dets) == 1

    # Higher threshold for "defect" filters it out post-fusion
    stub.seen_confs.clear()
    dets_filtered = tp(img, conf={"defect": 0.8, "scratch": 0.1})
    assert stub.seen_confs[0] == pytest.approx(0.1)
    assert len(dets_filtered) == 0

    # Explicit inner_conf on constructor overrides default min(conf_min, 0.1)
    stub.seen_confs.clear()
    tp_custom = tiled(stub, tile_size=300, overlap=0.2, full_image=False, inner_conf=0.25)
    tp_custom(img, conf=0.5)
    assert stub.seen_confs[0] == pytest.approx(0.25)

    # Internal _inner_conf overrides self.inner_conf
    stub.seen_confs.clear()
    tp_custom(img, conf=0.5, _inner_conf=0.02)
    assert stub.seen_confs[0] == pytest.approx(0.02)


def test_tiled_warmup_and_class_names():
    stub = _CoordStubDetector()
    tp = tiled(stub, tile_size=(320, 640))
    assert tp.class_names == ["defect", "scratch"]
    assert tp.warmup(n=3) is tp
    assert stub.warmup_calls == [(3, (320, 640))]
    assert tp.warmup(n=1, shape=(480, 480)) is tp
    assert stub.warmup_calls[-1] == (1, (480, 480))


def test_tiled_import_is_torch_free():
    code = (
        "import sys, odii; "
        "_ = odii.tiled; "
        "import odii.enhancers.tiled; "
        "assert 'torch' not in sys.modules, 'torch was imported!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
