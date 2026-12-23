import subprocess
import sys

import numpy as np
import pytest

from odii.models.yolox import YoloxPostprocessor, YoloxPreprocessor
from odii.post import YoloNMS
from odii.pre import Letterbox

# 2000 px along one side at size 640 scales the other side to 0.32 px, which rounds to 0
THIN = [((1, 2000), (0.32, 1.0)), ((2000, 1), (1.0, 0.32))]


@pytest.mark.parametrize(("shape", "ratio"), THIN, ids=["wide", "tall"])
def test_letterbox_thin_image_keeps_each_side_at_least_one_pixel(shape, ratio):
    x, meta = Letterbox(640)(np.zeros((*shape, 3), np.uint8))
    assert x.shape == (1, 3, 640, 640)
    np.testing.assert_allclose(meta.ratio, ratio)


@pytest.mark.parametrize(("shape", "ratio"), THIN, ids=["wide", "tall"])
def test_yolox_thin_image_keeps_each_side_at_least_one_pixel(shape, ratio):
    x, meta = YoloxPreprocessor(640)(np.zeros((*shape, 3), np.uint8))
    assert x.shape == (1, 3, 640, 640)
    np.testing.assert_allclose(meta.ratio, ratio)


def test_yolox_thin_image_boxes_map_back_per_axis():
    _, meta = YoloxPreprocessor(640)(np.zeros((1, 2000, 3), np.uint8))
    raw = np.zeros((1, 1, 7), np.float32)
    raw[0, 0] = [320, 0.5, 100, 1, 0.9, 0.9, 0.1]  # cx, cy, w, h, objectness, class scores
    det = YoloxPostprocessor(num_classes=2).post_batch(raw, [meta], 0.5, 0.45)[0]
    np.testing.assert_allclose(det.xyxy, [[843.75, 0.0, 1156.25, 1.0]], atol=1e-3)


def test_letterbox_and_yolo_nms_never_import_torch():
    code = (
        "import sys, numpy as np; from odii.pre import Letterbox; from odii.post import YoloNMS; "
        "img = np.zeros((100, 200, 3), np.uint8); "
        "x, meta = Letterbox(640)(img); "
        "raw = np.zeros((1, 1, 6), np.float32); "
        "raw[0, 0] = [320, 320, 40, 40, 0.9, 1.0]; "
        "d = YoloNMS()(raw, meta, 0.5, 0.45); "
        "assert isinstance(x, np.ndarray) and len(d) == 1; "
        "sys.exit(int('torch' in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_letterbox_and_yolo_nms_batch_with_empty_middle_item():
    imgs = [np.full((100, 200, 3), i * 10, np.uint8) for i in range(3)]
    x, metas = Letterbox(640).pre_batch(imgs)
    assert isinstance(x, np.ndarray) and x.shape == (3, 3, 640, 640)

    raw = np.zeros((3, 2, 6), np.float32)
    raw[0, 0] = [320, 320, 50, 50, 0.9, 1.0]
    raw[2, 0] = [320, 320, 60, 60, 0.85, 1.0]
    dets = YoloNMS().post_batch(raw, metas, 0.5, 0.45)
    assert [len(d) for d in dets] == [1, 0, 1]


def test_letterbox_empty_batch():
    x, metas = Letterbox(640).pre_batch([])
    assert isinstance(x, np.ndarray) and x.shape == (0, 3, 640, 640)
    assert metas == []


def test_yolo_nms_numpy_class_aware_vs_agnostic_and_round_boxes():
    img = np.zeros((200, 200, 3), np.uint8)
    _, meta = Letterbox(200)(img)
    raw = np.zeros((1, 2, 7), np.float32)
    # Same box, different classes (0 and 1)
    raw[0, 0] = [100.2, 100.3, 40.0, 40.0, 0.9, 1.0, 0.0]
    raw[0, 1] = [100.2, 100.3, 40.0, 40.0, 0.8, 0.0, 1.0]

    d_aware = YoloNMS(agnostic=False)(raw, meta, 0.5, 0.45)
    assert len(d_aware) == 2

    d_agnostic = YoloNMS(agnostic=True, round_boxes=True)(raw, meta, 0.5, 0.45)
    assert len(d_agnostic) == 1
    np.testing.assert_allclose(d_agnostic.xyxy[0], np.round(d_agnostic.xyxy[0]))


def test_yolo_nms_torch_filters_before_cpu_numpy():
    torch = pytest.importorskip("torch")

    img = np.zeros((100, 200, 3), np.uint8)
    _, meta = Letterbox(640)(img, device=torch.device("cpu"))

    raw = torch.zeros(1, 5, 7, dtype=torch.float32)
    # Only row 3 passes conf=0.5
    raw[0, 0] = torch.tensor([320, 320, 40, 40, 0.1, 1.0, 0.0])
    raw[0, 3] = torch.tensor([320, 320, 40, 40, 0.9, 0.8, 0.0])
    d = YoloNMS()(raw, meta, 0.5, 0.45)
    assert len(d) == 1
    assert d.class_ids[0] == 0
    assert d.scores[0] == pytest.approx(0.72)

    # Batch with tuple wrapper and empty middle item
    batch_raw = torch.zeros(3, 2, 6, dtype=torch.float32)
    batch_raw[0, 0] = torch.tensor([320, 320, 50, 50, 0.9, 1.0])
    batch_raw[2, 0] = torch.tensor([320, 320, 60, 60, 0.85, 1.0])
    dets = YoloNMS().post_batch((batch_raw, None), [meta, meta, meta], 0.5, 0.45)
    assert [len(item) for item in dets] == [1, 0, 1]
