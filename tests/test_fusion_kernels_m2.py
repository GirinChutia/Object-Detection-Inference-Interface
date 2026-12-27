import subprocess
import sys

import numpy as np
import pytest

from odii._kernels import batched_diou_nms, batched_soft_nms, diou_nms, soft_nms, wbf


def test_fusion_kernels_are_torch_free():
    code = (
        "import sys, numpy as np; from odii._kernels import soft_nms, diou_nms, wbf; "
        "b = np.array([[0,0,10,10],[1,1,11,11]], np.float32); s = np.array([0.9,0.8], np.float32); "
        "soft_nms(b, s); diou_nms(b, s); wbf([b], [s], [np.array([0,0])]); "
        "sys.exit(int('torch' in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_soft_nms_decays_overlapping_box_and_keeps_it():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    scores = np.array([0.9, 0.8, 0.7], np.float32)
    idx, new_scores = soft_nms(
        boxes, scores, iou_threshold=0.5, sigma=0.5, score_threshold=0.05, method="gaussian"
    )
    assert idx.dtype == np.int64
    assert new_scores.dtype == np.float32
    assert len(idx) == 3
    assert idx[0] == 0 and new_scores[0] == pytest.approx(0.9)
    pos1 = int(np.where(idx == 1)[0][0])
    assert new_scores[pos1] < 0.8  # decayed by overlap
    idx_lin, sc_lin = soft_nms(
        boxes, scores, iou_threshold=0.5, score_threshold=0.05, method="linear"
    )
    assert idx_lin.dtype == np.int64
    assert sc_lin.dtype == np.float32
    assert len(idx_lin) == 3 and sc_lin[int(np.where(idx_lin == 1)[0][0])] < 0.8
    # Linear decay formula: score * (1 - iou)
    # IoU([0,0,10,10], [1,1,11,11]) = 81 / (200 - 81) = 81 / 119
    expected_lin = 0.8 * (1.0 - 81.0 / 119.0)
    assert sc_lin[int(np.where(idx_lin == 1)[0][0])] == pytest.approx(expected_lin, abs=1e-5)
    # Gaussian decay formula: score * exp(-iou^2 / sigma)
    expected_gauss = 0.8 * np.exp(-((81.0 / 119.0) ** 2) / 0.5)
    assert new_scores[pos1] == pytest.approx(expected_gauss, abs=1e-5)


def test_diou_nms_and_batched_variants():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [0, 0, 10, 10]], np.float32)
    scores = np.array([0.9, 0.8, 0.85], np.float32)
    cls = np.array([0, 0, 1], np.int64)
    keep = diou_nms(boxes, scores, iou_threshold=0.5)
    assert keep.dtype == np.int64
    assert keep.tolist() == [0]
    bkeep = batched_diou_nms(boxes, scores, cls, iou_threshold=0.5)
    assert bkeep.dtype == np.int64
    assert bkeep.tolist() == [0, 2]
    b_idx, b_scores = batched_soft_nms(boxes, scores, cls, iou_threshold=0.5, score_threshold=0.05)
    assert b_idx.dtype == np.int64 and b_scores.dtype == np.float32
    assert set(b_idx.tolist()) == {0, 1, 2}
    # Index 2 (class 1) must NOT be decayed by index 0 (class 0)
    assert b_scores[int(np.where(b_idx == 2)[0][0])] == pytest.approx(0.85)


def test_diou_nms_penalty_keeps_distant_center_box():
    # Box 0 and Box 1 have identical IoU = 0.5 overlap? Construct:
    # Box 0: [0,0,10,10] (area 100), Box 1: [4,0,14,10] (area 100)
    # inter = 60, union = 140, IoU = 60/140 = 0.4286
    # centers: (5,5) vs (9,5) -> rho^2 = 16
    # enclosing: [0,0,14,10] -> c^2 = 14^2 + 10^2 = 296
    # DIoU = 60/140 - 16/296 = 0.3745 < 0.4 < IoU (0.4286)
    boxes = np.array([[0, 0, 10, 10], [4, 0, 14, 10]], np.float32)
    scores = np.array([0.9, 0.8], np.float32)
    assert diou_nms(boxes, scores, iou_threshold=0.4).tolist() == [0, 1]


def test_wbf_fuses_boxes_and_computes_disagreement():
    # 3 sources: first two agree on box around [10,10,50,50]; third also has a 1-of-3 lone box
    b1 = np.array([[10, 10, 50, 50]], np.float32)
    b2 = np.array([[12, 10, 52, 50]], np.float32)
    b3 = np.array([[10, 10, 50, 50], [200, 200, 240, 240]], np.float32)
    s1, s2, s3 = (
        np.array([0.9], np.float32),
        np.array([0.8], np.float32),
        np.array([0.85, 0.6], np.float32),
    )
    l1, l2, l3 = np.array([0]), np.array([0]), np.array([0, 1])

    boxes, scores, labels, disagreement = wbf(
        [b1, b2, b3], [s1, s2, s3], [l1, l2, l3], iou_threshold=0.55
    )
    assert boxes.dtype == np.float32
    assert scores.dtype == np.float32
    assert labels.dtype == np.int64
    assert disagreement.dtype == np.float32
    assert len(boxes) == 2
    # Cluster 0 (seen in 3/3 sources): high score, low disagreement
    assert labels[0] == 0 and scores[0] == pytest.approx((0.9 + 0.8 + 0.85) / 3, abs=1e-4)
    assert 0.0 <= disagreement[0] < 0.15
    # Cluster 1 (seen in 1/3 sources): disagreement = 0.5*(1 - 1/3) + 0.5*(1 - 1.0) = 1/3
    assert labels[1] == 1 and disagreement[1] == pytest.approx(1.0 / 3.0, abs=1e-5)

    eb, es, el, ed = wbf([], [], [])
    assert eb.shape == (0, 4) and eb.dtype == np.float32
    assert es.shape == (0,) and es.dtype == np.float32
    assert el.shape == (0,) and el.dtype == np.int64
    assert ed.shape == (0,) and ed.dtype == np.float32


def test_wbf_conf_type_max_weights_and_skip_thr():
    b1 = np.array([[0, 0, 10, 10], [100, 100, 110, 110]], np.float32)
    b2 = np.array([[0, 0, 10, 10]], np.float32)
    s1 = np.array([0.8, 0.1], np.float32)
    s2 = np.array([0.4], np.float32)
    l1 = np.array([0, 0])
    l2 = np.array([0])

    boxes, scores, labels, disagreement = wbf(
        [b1, b2],
        [s1, s2],
        [l1, l2],
        weights=[3.0, 1.0],
        iou_threshold=0.55,
        skip_box_thr=0.2,
        conf_type="max",
    )
    assert len(boxes) == 1
    assert labels[0] == 0
    # max weighted score = max(0.8*3, 0.4*1) / max(3, 1) = 0.8
    assert scores[0] == pytest.approx(0.8, abs=1e-5)
    assert disagreement[0] == pytest.approx(0.0, abs=1e-5)


def test_wbf_weighted_box_coordinates_and_avg_score():
    b1 = np.array([[0, 0, 10, 10]], np.float32)
    b2 = np.array([[2, 0, 12, 10]], np.float32)
    s1 = np.array([0.9], np.float32)
    s2 = np.array([0.3], np.float32)
    l1 = np.array([2])
    l2 = np.array([2])

    boxes, scores, labels, _ = wbf(
        [b1, b2], [s1, s2], [l1, l2], weights=[1.0, 1.0], iou_threshold=0.5, conf_type="avg"
    )
    assert len(boxes) == 1
    assert labels[0] == 2
    assert scores[0] == pytest.approx(0.6, abs=1e-5)
    expected_x1 = (0.0 * 0.9 + 2.0 * 0.3) / (0.9 + 0.3)
    expected_x2 = (10.0 * 0.9 + 12.0 * 0.3) / (0.9 + 0.3)
    np.testing.assert_allclose(boxes[0], [expected_x1, 0.0, expected_x2, 10.0], atol=1e-5)


def test_empty_and_zero_area_and_validation():
    empty_b = np.empty((0, 4), np.float32)
    empty_s = np.empty((0,), np.float32)
    empty_c = np.empty((0,), np.int64)

    si, ss = soft_nms(empty_b, empty_s)
    assert si.shape == (0,) and si.dtype == np.int64
    assert ss.shape == (0,) and ss.dtype == np.float32

    bsi, bss = batched_soft_nms(empty_b, empty_s, empty_c)
    assert bsi.shape == (0,) and bss.shape == (0,)

    assert diou_nms(empty_b, empty_s).shape == (0,)
    assert batched_diou_nms(empty_b, empty_s, empty_c).shape == (0,)

    # Zero-area boxes should not produce NaN/Inf or warnings
    zero_b = np.array([[5, 5, 5, 5], [5, 5, 5, 5], [10, 10, 2, 2]], np.float32)
    zero_s = np.array([0.9, 0.8, 0.7], np.float32)
    zero_c = np.array([0, 0, 0], np.int64)
    idx, sc = soft_nms(zero_b, zero_s, score_threshold=0.05)
    assert np.all(np.isfinite(sc)) and len(idx) == 3
    d_idx = diou_nms(zero_b, zero_s, iou_threshold=0.5)
    assert len(d_idx) >= 1
    wb, ws, wl, wd = wbf([zero_b], [zero_s], [zero_c])
    assert wb.shape[0] == ws.shape[0] == wl.shape[0] == wd.shape[0]
    assert np.all(np.isfinite(wb)) and np.all(np.isfinite(ws)) and np.all(np.isfinite(wd))

    # Validation
    with pytest.raises(ValueError, match="method"):
        soft_nms(zero_b, zero_s, method="invalid")
    with pytest.raises(ValueError, match="conf_type"):
        wbf([zero_b], [zero_s], [zero_c], conf_type="invalid")
    with pytest.raises(ValueError, match="length"):
        wbf([zero_b], [], [zero_c])
    with pytest.raises(ValueError, match="weights"):
        wbf([zero_b], [zero_s], [zero_c], weights=[1.0, 2.0])
    with pytest.raises(ValueError, match="non-negative"):
        wbf([zero_b], [zero_s], [zero_c], weights=[-1.0])
    with pytest.raises(ValueError, match="sigma"):
        soft_nms(zero_b, zero_s, sigma=0.0, method="gaussian")


def test_wbf_duplicate_boxes_from_one_source_do_not_add_up():
    b = np.array([[10, 10, 50, 50], [10, 10, 50, 50]], np.float32)
    s = np.array([0.9, 0.9], np.float32)
    lbl = np.array([0, 0], np.int64)
    _, scores, _, _ = wbf([b], [s], [lbl], conf_type="avg")
    assert len(scores) == 1
    assert scores[0] == pytest.approx(0.9)


def test_wbf_counts_each_pass_once_per_cluster():
    # one pass repeats its box, as models without NMS do
    box = np.array([[10, 10, 50, 50]], np.float32)
    near = np.array([[10, 10, 50, 50], [12, 10, 52, 50], [11, 11, 51, 51]], np.float32)
    boxes, scores, _, disagreement = wbf(
        [near, box], [np.array([0.8, 0.5, 0.4]), np.array([0.6])],
        [np.zeros(3, int), np.zeros(1, int)], iou_threshold=0.5,
    )
    assert len(boxes) == 1
    np.testing.assert_allclose(scores, [0.7], atol=1e-6)  # (0.8 + 0.6) / 2
    np.testing.assert_allclose(boxes[0], box[0], atol=1e-5)
    np.testing.assert_allclose(disagreement, [0.0], atol=1e-6)
