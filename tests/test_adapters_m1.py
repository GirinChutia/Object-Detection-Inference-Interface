import inspect
import subprocess
import sys

import numpy as np
import pytest

from odii.models.yolov4 import DarknetPostprocessor, StretchResize, _DarknetStage
from odii.models.yolov4 import build as yolov4_build
from odii.models.yolox import YoloxPostprocessor, YoloxPreprocessor
from odii.models.yolox import build as yolox_build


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


def test_yolov4_stretch_resize_and_darknet_post_batch_numpy():
    imgs = [np.full((100, 200, 3), 50, np.uint8), np.full((200, 100, 3), 50, np.uint8)]
    x, metas = StretchResize(416, 416).pre_batch(imgs)
    assert isinstance(x, np.ndarray) and x.shape == (2, 3, 416, 416) and x.dtype == np.float32

    boxes = np.zeros((2, 1, 1, 4), np.float32)
    boxes[0, 0, 0] = [0.1, 0.2, 0.5, 0.6]
    boxes[1, 0, 0] = [0.2, 0.2, 0.4, 0.4]
    confs = np.zeros((2, 1, 2), np.float32)
    confs[0, 0, 1] = 0.9
    confs[1, 0, 0] = 0.4
    dets = DarknetPostprocessor().post_batch([boxes, confs], metas, 0.5, 0.45)
    assert [len(d) for d in dets] == [1, 0]


def test_yolox_and_yolov4_stages_never_import_torch():
    code = (
        "import sys, numpy as np; "
        "from odii.models.yolox import YoloxPreprocessor, YoloxPostprocessor; "
        "from odii.models.yolov4 import StretchResize, DarknetPostprocessor; "
        "img = np.full((100, 150, 3), 30, np.uint8); "
        "x1, m1 = YoloxPreprocessor(640)(img); "
        "x1b, m1b = YoloxPreprocessor(640).pre_batch([img, img]); "
        "raw1 = np.zeros((2, 1, 7), np.float32); "
        "raw1[0, 0] = [100, 100, 20, 20, 0.9, 0.9, 0.1]; "
        "d1 = YoloxPostprocessor(2)(raw1[:1], m1, 0.5, 0.45); "
        "d1b = YoloxPostprocessor(2).post_batch(raw1, m1b, 0.5, 0.45); "
        "assert isinstance(x1, np.ndarray) and x1b.shape == (2, 3, 640, 640); "
        "assert len(d1) == 1 and [len(d) for d in d1b] == [1, 0]; "
        "x2, m2 = StretchResize(416, 416)(img); "
        "x2b, m2b = StretchResize(416, 416).pre_batch([img, img]); "
        "b2 = np.zeros((2, 1, 1, 4), np.float32); b2[0, 0, 0] = [0.1, 0.2, 0.5, 0.6]; "
        "c2 = np.zeros((2, 1, 2), np.float32); c2[0, 0, 1] = 0.9; "
        "d2 = DarknetPostprocessor()([b2[:1], c2[:1]], m2, 0.5, 0.45); "
        "d2b = DarknetPostprocessor().post_batch([b2, c2], m2b, 0.5, 0.45); "
        "assert isinstance(x2, np.ndarray) and x2b.shape == (2, 3, 416, 416); "
        "assert len(d2) == 1 and [len(d) for d in d2b] == [1, 0]; "
        "sys.exit(int('torch' in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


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


def test_darknet_post_strict_gt_per_class_nms_truncate_and_order():
    _, meta = StretchResize(416, 416)(np.zeros((100, 200, 3), np.uint8))

    boxes = np.zeros((1, 4, 1, 4), np.float32)
    # Row 0: class 1, high score 0.95 (overlapping with row 1)
    boxes[0, 0, 0] = [0.105, 0.205, 0.505, 0.605]
    # Row 1: class 0, lower score 0.80 (same box, different class -> both kept; class 0 comes first!)
    boxes[0, 1, 0] = [0.105, 0.205, 0.505, 0.605]
    # Row 2: class 0, exact conf boundary 0.5 -> DROPPED (strict >)
    boxes[0, 2, 0] = [0.6, 0.6, 0.8, 0.8]
    # Row 3: class 1, lower overlapping with row 0 -> suppressed by NMS
    boxes[0, 3, 0] = [0.105, 0.205, 0.505, 0.605]

    confs = np.zeros((1, 4, 2), np.float32)
    confs[0, 0, 1] = 0.95
    confs[0, 1, 0] = 0.80
    confs[0, 2, 0] = 0.50
    confs[0, 3, 1] = 0.70

    d_trunc = DarknetPostprocessor(truncate=True)([boxes, confs], meta, 0.5, 0.45)
    assert d_trunc.class_ids.tolist() == [0, 1]
    np.testing.assert_array_equal(d_trunc.xyxy, np.trunc(d_trunc.xyxy))

    d_float = DarknetPostprocessor(truncate=False)([boxes, confs], meta, 0.5, 0.45)
    assert d_float.class_ids.tolist() == [0, 1]
    assert not np.array_equal(d_float.xyxy, np.trunc(d_float.xyxy))


def test_darknet_stage_inherits_model_stage_without_per_call_eval():
    torch = pytest.importorskip("torch")

    class CountingModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.eval_calls = 0

        def eval(self):
            self.eval_calls += 1
            return super().eval()

        def forward(self, x):
            assert torch.is_inference_mode_enabled()
            return x

    mod = CountingModule()
    stage = _DarknetStage(mod)
    stage.to("cpu")
    calls_after_to = mod.eval_calls
    out = stage(np.zeros((1, 3, 8, 8), np.float32))
    assert isinstance(out, torch.Tensor)
    assert mod.eval_calls == calls_after_to


def test_build_signatures_accept_dtype():
    for fn in (yolox_build, yolov4_build):
        sig = inspect.signature(fn)
        assert "dtype" in sig.parameters
        assert sig.parameters["dtype"].default == "fp32"
