
import numpy as np
import pytest

from odii.models.yolov4 import StretchResize
from odii.models.yolox import YoloxPostprocessor, YoloxPreprocessor


def test_yolox_pre_and_post_batch_numpy():
    imgs = [np.full((120, 160, 3), 80, np.uint8), np.full((200, 100, 3), 40, np.uint8)]
    x, metas = YoloxPreprocessor(size=640).pre_batch(imgs)
    assert isinstance(x, np.ndarray) and x.shape == (2, 3, 640, 640) and x.dtype == np.float32

    raw = np.zeros((2, 2, 7), np.float32)
    raw[0, 0] = [100, 100, 40, 40, 0.9, 0.9, 0.1]
    raw[1, 0] = [50, 50, 20, 20, 0.8, 0.2, 0.9]
    dets = YoloxPostprocessor(num_classes=2).post_batch(raw, metas, 0.5, 0.45)
    assert [len(d) for d in dets] == [1, 1]
    assert dets[0].class_ids[0] == 0 and dets[1].class_ids[0] == 1


def test_yolox_empty_batch_and_single_matches_batch_and_valtransform():
    from odii._vendor.yolox.data.data_augment import ValTransform

    pre = YoloxPreprocessor(size=640)
    empty_x, empty_m = pre.pre_batch([])
    assert isinstance(empty_x, np.ndarray) and empty_x.shape == (0, 3, 640, 640)
    assert empty_m == []

    rng = np.random.default_rng(0)
    img_a = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
    img_b = rng.integers(0, 256, size=(200, 100, 3), dtype=np.uint8)

    xa, ma = pre(img_a)
    xb, mb = pre(img_b)
    x_batch, m_batch = pre.pre_batch([img_a, img_b])

    np.testing.assert_array_equal(x_batch[0], xa[0])
    np.testing.assert_array_equal(x_batch[1], xb[0])
    assert m_batch == [ma, mb]

    ref_a, _ = ValTransform(legacy=False)(img_a, None, (640, 640))
    np.testing.assert_array_equal(xa[0], ref_a)


def test_yolox_post_boundary_class_agnostic_and_no_input_mutation():
    torch = pytest.importorskip("torch")

    _, meta = YoloxPreprocessor(size=640)(np.zeros((320, 640, 3), np.uint8))
    raw = torch.zeros((2, 3, 7), dtype=torch.float32)
    # Image 0: two overlapping boxes of different classes -> class-agnostic NMS keeps 1
    raw[0, 0] = torch.tensor([100.0, 100.0, 40.0, 40.0, 0.9, 0.9, 0.1])
    raw[0, 1] = torch.tensor([100.0, 100.0, 40.0, 40.0, 0.8, 0.1, 0.9])
    # Exact boundary score == conf (0.5 * 1.0 = 0.5) should be kept (>=)
    raw[0, 2] = torch.tensor([300.0, 300.0, 20.0, 20.0, 0.5, 1.0, 0.0])
    # Image 1: empty (below conf)
    raw[1, 0] = torch.tensor([50.0, 50.0, 20.0, 20.0, 0.4, 1.0, 0.0])

    raw_orig = raw.clone()
    post = YoloxPostprocessor(num_classes=2)
    dets = post.post_batch(raw, [meta, meta], 0.5, 0.45)

    assert torch.equal(raw, raw_orig), "YoloxPostprocessor must not mutate input tensor"
    assert [len(d) for d in dets] == [2, 0]
    assert dets[0].class_ids.tolist() == [0, 0]


def test_yolov4_stretch_resize_empty_batch_and_parity():
    pre = StretchResize(416, 416)
    empty_x, empty_m = pre.pre_batch([])
    assert isinstance(empty_x, np.ndarray) and empty_x.shape == (0, 3, 416, 416)
    assert empty_m == []

    rng = np.random.default_rng(1)
    img_a = rng.integers(0, 256, size=(100, 200, 3), dtype=np.uint8)
    img_b = rng.integers(0, 256, size=(200, 100, 3), dtype=np.uint8)
    xa, ma = pre(img_a)
    xb, mb = pre(img_b)
    x_batch, m_batch = pre.pre_batch([img_a, img_b])

    np.testing.assert_allclose(x_batch[0], xa[0], atol=0, rtol=0)
    np.testing.assert_allclose(x_batch[1], xb[0], atol=0, rtol=0)
    assert m_batch == [ma, mb]
