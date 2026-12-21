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


def test_yolov3_v6_v7_numpy_pre_fixed_size_and_batch_post():
    from odii.models.yolov3 import SquarePadResize, Yolov3Postprocessor
    from odii.models.yolov6 import Yolov6Postprocessor, Yolov6Preprocessor
    from odii.models.yolov7 import Yolov7Postprocessor, Yolov7Preprocessor

    imgs = [np.full((100, 200, 3), 60, np.uint8), np.full((200, 100, 3), 60, np.uint8)]
    x3, m3 = SquarePadResize(416).pre_batch(imgs)
    assert isinstance(x3, np.ndarray) and x3.shape == (2, 3, 416, 416)
    raw3 = np.zeros((2, 1, 6), np.float32)
    raw3[0, 0] = [208, 208, 40, 40, 0.9, 1.0]
    assert [len(d) for d in Yolov3Postprocessor().post_batch(raw3, m3, 0.5, 0.45)] == [1, 0]

    for PreCls, PostCls in (
        (Yolov6Preprocessor, Yolov6Postprocessor),
        (Yolov7Preprocessor, Yolov7Postprocessor),
    ):
        xf, mf = PreCls(size=640, fixed_size=True).pre_batch(imgs)
        assert isinstance(xf, np.ndarray) and xf.shape == (2, 3, 640, 640)
        xv, _ = PreCls(size=640)(imgs[0])
        assert xv.shape[2] < xv.shape[3]
        raw = np.zeros((2, 1, 6), np.float32)
        raw[0, 0] = [320, 320, 40, 40, 0.9, 1.0]
        assert [len(d) for d in PostCls().post_batch(raw, mf, 0.5, 0.45)] == [1, 0]


def test_yolov3_v6_v7_stages_never_import_torch():
    code = (
        "import sys, numpy as np\n"
        "from odii.models.yolov3 import SquarePadResize, Yolov3Postprocessor\n"
        "from odii.models.yolov6 import Yolov6Preprocessor, Yolov6Postprocessor\n"
        "from odii.models.yolov7 import Yolov7Preprocessor, Yolov7Postprocessor\n"
        "img = np.full((100, 200, 3), 60, np.uint8)\n"
        "x3, m3 = SquarePadResize(416)(img)\n"
        "x3b, m3b = SquarePadResize(416).pre_batch([img, img])\n"
        "raw3 = np.zeros((2, 1, 6), np.float32)\n"
        "raw3[0, 0] = [208, 208, 40, 40, 0.9, 1.0]\n"
        "assert isinstance(x3, np.ndarray) and x3b.shape == (2, 3, 416, 416)\n"
        "assert len(Yolov3Postprocessor()(raw3[:1], m3, 0.5, 0.45)) == 1\n"
        "assert [len(d) for d in Yolov3Postprocessor().post_batch(raw3, m3b, 0.5, 0.45)] == [1, 0]\n"
        "for Pre, Post in ((Yolov6Preprocessor, Yolov6Postprocessor), (Yolov7Preprocessor, Yolov7Postprocessor)):\n"
        "    x, m = Pre(640)(img)\n"
        "    xf, mf = Pre(640, fixed_size=True).pre_batch([img, img])\n"
        "    raw = np.zeros((2, 1, 6), np.float32)\n"
        "    raw[0, 0] = [320, 320, 40, 40, 0.9, 1.0]\n"
        "    assert isinstance(x, np.ndarray) and xf.shape == (2, 3, 640, 640)\n"
        "    assert len(Post()(raw[:1], m, 0.5, 0.45)) == 1\n"
        "    assert [len(d) for d in Post().post_batch(raw, mf, 0.5, 0.45)] == [1, 0]\n"
        "sys.exit(int('torch' in sys.modules))\n"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_yolov3_v6_v7_empty_batch_and_single_matches_batch():
    from odii.models.yolov3 import SquarePadResize
    from odii.models.yolov6 import Yolov6Preprocessor
    from odii.models.yolov7 import Yolov7Preprocessor

    rng = np.random.default_rng(7)
    img_a = rng.integers(0, 256, size=(100, 200, 3), dtype=np.uint8)
    img_b = rng.integers(0, 256, size=(200, 100, 3), dtype=np.uint8)

    pre3 = SquarePadResize(416)
    ex3, em3 = pre3.pre_batch([])
    assert isinstance(ex3, np.ndarray) and ex3.shape == (0, 3, 416, 416) and em3 == []
    x3a, m3a = pre3(img_a)
    x3b, m3b = pre3(img_b)
    x3_batch, m3_batch = pre3.pre_batch([img_a, img_b])
    np.testing.assert_array_equal(x3_batch[0], x3a[0])
    np.testing.assert_array_equal(x3_batch[1], x3b[0])
    assert m3_batch == [m3a, m3b]

    for PreCls in (Yolov6Preprocessor, Yolov7Preprocessor):
        pre_fixed = PreCls(size=640, stride=32, fixed_size=True)
        exf, emf = pre_fixed.pre_batch([])
        assert isinstance(exf, np.ndarray) and exf.shape == (0, 3, 640, 640) and emf == []
        xfa, mfa = pre_fixed(img_a)
        xfb, mfb = pre_fixed(img_b)
        xf_batch, mf_batch = pre_fixed.pre_batch([img_a, img_b])
        np.testing.assert_array_equal(xf_batch[0], xfa[0])
        np.testing.assert_array_equal(xf_batch[1], xfb[0])
        assert mf_batch == [mfa, mfb]

        pre_auto = PreCls(size=640, stride=32, fixed_size=False)
        exa, ema = pre_auto.pre_batch([])
        assert exa == [] and ema == []
        xaa, maa = pre_auto(img_a)
        xaa2, maa2 = pre_auto.pre_batch([img_a, img_a])
        assert isinstance(xaa2, np.ndarray) and xaa2.shape[0] == 2
        np.testing.assert_array_equal(xaa2[0], xaa[0])
        assert maa2 == [maa, maa]
        xmixed, mmixed = pre_auto.pre_batch([img_a, img_b])
        assert isinstance(xmixed, list) and len(xmixed) == 2
        np.testing.assert_array_equal(xmixed[0][0], xaa[0])
        assert mmixed[0] == maa


def test_yolov3_v6_v7_post_semantics_and_no_input_mutation():
    torch = pytest.importorskip("torch")
    from odii.models.yolov3 import SquarePadResize, Yolov3Postprocessor
    from odii.models.yolov6 import Yolov6Postprocessor, Yolov6Preprocessor
    from odii.models.yolov7 import Yolov7Postprocessor, Yolov7Preprocessor

    img = np.zeros((100, 200, 3), np.uint8)
    _, m3 = SquarePadResize(416)(img)
    _, m6 = Yolov6Preprocessor(640, fixed_size=False)(img)
    _, m7 = Yolov7Preprocessor(640, fixed_size=False)(img)

    # YOLOv3: multi_label=True for nc>1, strict > conf, per-class NMS, truncated boxes
    raw3 = torch.zeros((2, 2, 7), dtype=torch.float32)
    raw3[0, 0] = torch.tensor([208.3, 208.7, 40.0, 40.0, 0.9, 0.8, 0.7])  # both cls > 0.5
    raw3[0, 1] = torch.tensor([100.0, 100.0, 20.0, 20.0, 0.5, 1.0, 0.0])  # exact boundary dropped
    orig3 = raw3.clone()
    d3 = Yolov3Postprocessor().post_batch(raw3, [m3, m3], 0.5, 0.45)
    assert torch.equal(raw3, orig3)
    assert [len(d) for d in d3] == [2, 0]
    assert set(d3[0].class_ids.tolist()) == {0, 1}
    np.testing.assert_array_equal(d3[0].xyxy, np.trunc(d3[0].xyxy))

    # YOLOv6: single best class per box, per-class NMS, rounded boxes
    raw6 = torch.zeros((2, 2, 7), dtype=torch.float32)
    raw6[0, 0] = torch.tensor([320.0, 176.0, 40.0, 40.0, 0.9, 0.8, 0.7])
    raw6[0, 1] = torch.tensor([320.0, 176.0, 40.0, 40.0, 0.85, 0.1, 0.9])
    orig6 = raw6.clone()
    d6 = Yolov6Postprocessor().post_batch(raw6, [m6, m6], 0.5, 0.45)
    assert torch.equal(raw6, orig6)
    assert [len(d) for d in d6] == [2, 0]
    assert set(d6[0].class_ids.tolist()) == {0, 1}
    np.testing.assert_array_equal(d6[0].xyxy, np.round(d6[0].xyxy))

    # YOLOv7: class-agnostic NMS by default, reversed output order, nc==1 uses obj conf directly
    raw7 = torch.zeros((2, 2, 7), dtype=torch.float32)
    raw7[0, 0] = torch.tensor([100.0, 100.0, 40.0, 40.0, 0.9, 0.9, 0.1])  # score 0.81
    raw7[0, 1] = torch.tensor([300.0, 100.0, 40.0, 40.0, 0.8, 0.1, 0.9])  # score 0.72
    orig7 = raw7.clone()
    d7 = Yolov7Postprocessor().post_batch(raw7, [m7, m7], 0.5, 0.45)
    assert torch.equal(raw7, orig7)
    assert [len(d) for d in d7] == [2, 0]
    assert d7[0].class_ids.tolist() == [1, 0]  # reversed order (lower score first)
    np.testing.assert_array_equal(d7[0].xyxy, np.round(d7[0].xyxy))

    raw7_1cls = np.array([[[320.0, 176.0, 40.0, 40.0, 0.8, 0.5]]], dtype=np.float32)
    d7_1 = Yolov7Postprocessor()(raw7_1cls, m7, 0.5, 0.45)
    assert len(d7_1) == 1
    np.testing.assert_allclose(d7_1.scores, [0.8], atol=1e-6)

    # YOLOv7 tuple input (pred, ...) and agnostic=True suppresses different-class overlap
    raw7_ov = np.zeros((1, 2, 7), dtype=np.float32)
    raw7_ov[0, 0] = [100.0, 100.0, 40.0, 40.0, 0.9, 0.9, 0.1]
    raw7_ov[0, 1] = [100.0, 100.0, 40.0, 40.0, 0.8, 0.1, 0.9]
    assert len(Yolov7Postprocessor(agnostic=True)((raw7_ov, None), m7, 0.5, 0.45)) == 1
    assert len(Yolov7Postprocessor(agnostic=False)(raw7_ov, m7, 0.5, 0.45)) == 2


def test_yolov3_v6_v7_stage_classes_no_per_call_eval():
    torch = pytest.importorskip("torch")
    from odii.models.yolov3 import _DarknetV3Stage
    from odii.models.yolov6 import _V6Stage
    from odii.models.yolov7 import _V7Stage

    class CountingV3(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.eval_calls = 0

        def eval(self):
            self.eval_calls += 1
            return super().eval()

        def forward(self, x):
            assert torch.is_inference_mode_enabled()
            return x

    class CountingV6(CountingV3):
        def forward(self, x):
            assert torch.is_inference_mode_enabled()
            return x, None

    class CountingV7(CountingV3):
        def forward(self, x, augment=False):
            assert torch.is_inference_mode_enabled()
            assert augment is False
            return (x, None)

    for StageCls, ModCls in (
        (_DarknetV3Stage, CountingV3),
        (_V6Stage, CountingV6),
        (_V7Stage, CountingV7),
    ):
        mod = ModCls()
        stage = StageCls(mod)
        stage.to("cpu")
        after_to = mod.eval_calls
        out = stage(np.zeros((1, 3, 8, 8), np.float32))
        assert isinstance(out, torch.Tensor)
        assert mod.eval_calls == after_to


def test_yolov3_v6_v7_build_signatures():
    from odii.models.yolov3 import build as v3_build
    from odii.models.yolov6 import build as v6_build
    from odii.models.yolov7 import build as v7_build

    for fn in (v3_build, v6_build, v7_build):
        sig = inspect.signature(fn)
        assert "dtype" in sig.parameters
        assert sig.parameters["dtype"].default == "fp32"
    for fn in (v6_build, v7_build):
        sig = inspect.signature(fn)
        assert "fixed_size" in sig.parameters
        assert sig.parameters["fixed_size"].default is False
