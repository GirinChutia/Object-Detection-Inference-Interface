import numpy as np
import pytest

torch = pytest.importorskip("torch")

import odii
from odii import Pipeline
from odii.post import SizeFilter, YoloNMS, ZoneFilter
from odii.pre import CLAHE, InputQualityGate, Letterbox, ROICrop, Windowing


class _BatchTrackerModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen_batches = []

    def forward(self, x):
        b = x.shape[0]
        self.seen_batches.append(b)
        out = torch.zeros(b, 2, 7, device=x.device)
        # Box 0: class 0 ("defect"), score 0.4, centered at (320, 320), 40x40
        out[:, 0] = torch.tensor([320, 320, 40, 40, 0.4, 1.0, 0.0], device=x.device)
        # Box 1: class 1 ("scratch"), score 0.85, centered at (160, 160), 40x40
        out[:, 1] = torch.tensor([160, 160, 40, 40, 0.85, 0.0, 1.0], device=x.device)
        return out


class _OverlapModel(torch.nn.Module):
    def forward(self, x):
        b = x.shape[0]
        out = torch.zeros(b, 2, 7, device=x.device)
        # Two heavily overlapping class-0 boxes
        out[:, 0] = torch.tensor([320, 320, 100, 100, 0.9, 1.0, 0.0], device=x.device)
        out[:, 1] = torch.tensor([325, 325, 100, 100, 0.8, 1.0, 0.0], device=x.device)
        return out


def test_pipeline_roi_crop_restores_original_coords_and_per_class_conf():
    mod = _BatchTrackerModel()
    p = Pipeline(
        Letterbox(640), mod, YoloNMS(merger="soft_nms"),
        class_names=["defect", "scratch"], device="cpu",
        model_output_format="yolo_xywh_obj_cls",
        pre_hooks=[CLAHE(), ROICrop((100, 50, 300, 250))],  # 200x200 crop at (100, 50)
        conf={"defect": 0.3, "scratch": 0.9},  # keeps defect (0.4), drops scratch (0.85)
    )
    img = np.full((400, 500, 3), 80, np.uint8)
    d = p(img)
    assert d.labels() == ["defect"]
    # Center of 200x200 crop is (100, 100) + offset (100, 50) = (200, 150)
    cx = (d.xyxy[0, 0] + d.xyxy[0, 2]) / 2
    cy = (d.xyxy[0, 1] + d.xyxy[0, 3]) / 2
    assert cx == pytest.approx(200.0, abs=1.5) and cy == pytest.approx(150.0, abs=1.5)


def test_pipeline_quality_gate_rejects_bad_frame_inside_batch():
    mod = _BatchTrackerModel()
    rng = np.random.default_rng(0)
    good = rng.integers(40, 215, (200, 200, 3), dtype=np.uint8)
    bad = np.zeros((200, 200, 3), dtype=np.uint8)
    p = Pipeline(
        Letterbox(640), mod, YoloNMS(),
        class_names=["defect", "scratch"], device="cpu",
        model_output_format="yolo_xywh_obj_cls",
        quality_gate=InputQualityGate(min_std=5.0, action="reject"),
        conf=0.3,
    )
    res = p([good, bad, good], batch_size=4)
    assert mod.seen_batches == [2]  # bad frame never hit the model!
    assert len(res[0]) == 2 and res[0].meta["quality"]["passed"] is True
    assert len(res[1]) == 0 and res[1].meta["quality"]["passed"] is False
    assert len(res[2]) == 2 and res[2].meta["quality"]["passed"] is True


def test_pipeline_quality_gate_single_reject_and_all_rejected_batch():
    mod = _BatchTrackerModel()
    bad = np.zeros((200, 200, 3), dtype=np.uint8)
    p = Pipeline(
        Letterbox(640), mod, YoloNMS(),
        class_names=["defect", "scratch"], device="cpu",
        model_output_format="yolo_xywh_obj_cls",
        quality_gate=InputQualityGate(min_std=5.0, action="reject"),
        conf=0.3,
    )
    det = p(bad)
    assert mod.seen_batches == []
    assert len(det) == 0
    assert det.class_names == ["defect", "scratch"]
    assert det.meta["quality"]["passed"] is False
    assert "low_std" in det.meta["quality"]["reasons"]

    res = p([bad, bad], batch_size=2)
    assert mod.seen_batches == []
    assert len(res) == 2
    assert all(len(d) == 0 and d.meta["quality"]["passed"] is False for d in res)


def test_pipeline_quality_gate_flag_and_runs_on_roi_crop():
    mod = _BatchTrackerModel()
    rng = np.random.default_rng(1)
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    # Only the ROI region is textured; outside is all zeros
    img[100:300, 100:300] = rng.integers(40, 215, (200, 200, 3), dtype=np.uint8)
    p_roi_good = Pipeline(
        Letterbox(640), mod, YoloNMS(),
        class_names=["defect", "scratch"], device="cpu",
        model_output_format="yolo_xywh_obj_cls",
        pre_hooks=[ROICrop((100, 100, 300, 300))],
        quality_gate=InputQualityGate(min_std=5.0, action="reject"),
        conf=0.3,
    )
    d = p_roi_good(img)
    assert len(d) == 2
    assert d.meta["quality"]["passed"] is True

    p_flag = Pipeline(
        Letterbox(640), mod, YoloNMS(),
        class_names=["defect", "scratch"], device="cpu",
        model_output_format="yolo_xywh_obj_cls",
        quality_gate=InputQualityGate(min_std=5.0, action="flag"),
        conf=0.3,
    )
    d_flag = p_flag(np.zeros((200, 200, 3), dtype=np.uint8))
    assert len(d_flag) == 2
    assert d_flag.meta["quality"]["passed"] is False


@pytest.mark.parametrize(
    "bad_arr",
    [
        np.linspace(0, 65535, 100 * 100, dtype=np.uint16).reshape(100, 100),
        np.zeros((100, 100), dtype=np.int16),
        np.zeros((100, 100, 3), dtype=np.float32),
        np.zeros((100, 100, 3), dtype=np.float64),
        np.zeros((100, 100, 4), dtype=np.uint8),
    ],
)
def test_pipeline_high_depth_float_and_4ch_require_windowing(bad_arr):
    mod = _BatchTrackerModel()
    p_no_win = Pipeline(
        Letterbox(640), mod, YoloNMS(), class_names=["defect", "scratch"],
        device="cpu", model_output_format="yolo_xywh_obj_cls",
    )
    with pytest.raises(ValueError, match="Windowing"):
        p_no_win(bad_arr)


def test_pipeline_16bit_requires_windowing_and_works_with_windowing(tmp_path):
    import cv2

    mod = _BatchTrackerModel()
    arr16 = np.linspace(0, 65535, 100 * 100, dtype=np.uint16).reshape(100, 100)
    png16 = tmp_path / "img16.png"
    cv2.imwrite(str(png16), arr16)

    p_no_win = Pipeline(
        Letterbox(640), mod, YoloNMS(), class_names=["defect", "scratch"],
        device="cpu", model_output_format="yolo_xywh_obj_cls",
    )
    with pytest.raises(ValueError, match="Windowing"):
        p_no_win(arr16)
    with pytest.raises(ValueError, match="Windowing"):
        p_no_win(png16)

    p_win = Pipeline(
        Letterbox(640), mod, YoloNMS(), class_names=["defect", "scratch"],
        device="cpu", model_output_format="yolo_xywh_obj_cls",
        pre_hooks=[Windowing(mode="percentile")], conf=0.3,
    )
    assert len(p_win(arr16)) == 2
    assert len(p_win(png16)) == 2


def test_pipeline_post_filters_and_call_time_classes():
    mod = _BatchTrackerModel()
    p = Pipeline(
        Letterbox(640), mod, YoloNMS(), class_names=["defect", "scratch"],
        device="cpu", model_output_format="yolo_xywh_obj_cls",
        conf=0.3,
        post_filters=[SizeFilter(min_area=1.0), ZoneFilter([[(0, 0), (640, 0), (640, 640), (0, 640)]])],
    )
    img = np.zeros((640, 640, 3), np.uint8)
    assert p(img, classes=["scratch"]).labels() == ["scratch"]
    assert p(img, exclude_classes=["scratch"]).labels() == ["defect"]


def test_pipeline_zone_filter_uses_original_coords_after_roi_crop():
    mod = _BatchTrackerModel()
    # Crop is (100, 50, 300, 250) -> defect center in original image is (200, 150)
    # Zone only covers x in [150, 250], y in [100, 200] -> keeps defect, drops scratch (150, 100)
    zone = ZoneFilter([[(175, 125), (225, 125), (225, 175), (175, 175)]])
    p = Pipeline(
        Letterbox(640), mod, YoloNMS(), class_names=["defect", "scratch"],
        device="cpu", model_output_format="yolo_xywh_obj_cls",
        pre_hooks=[ROICrop((100, 50, 300, 250))],
        conf=0.3,
        post_filters=[zone],
    )
    img = np.full((400, 500, 3), 80, np.uint8)
    d = p(img)
    assert d.labels() == ["defect"]


def test_yolo_nms_merger_validation_and_soft_nms_scores():
    with pytest.raises(ValueError, match="merger"):
        YoloNMS(merger="invalid_merger")

    p_nms = Pipeline(
        Letterbox(640), _OverlapModel(), YoloNMS(merger="nms"),
        class_names=["defect", "scratch"], device="cpu",
        model_output_format="yolo_xywh_obj_cls", conf=0.3, iou=0.45,
    )
    p_soft = Pipeline(
        Letterbox(640), _OverlapModel(), YoloNMS(merger="soft_nms"),
        class_names=["defect", "scratch"], device="cpu",
        model_output_format="yolo_xywh_obj_cls", conf=0.3, iou=0.45,
    )
    img = np.zeros((640, 640, 3), np.uint8)
    d_nms = p_nms(img)
    d_soft = p_soft(img)
    assert len(d_nms) == 1
    assert len(d_soft) == 2
    assert d_soft.scores[0] == pytest.approx(0.9, abs=1e-4)
    # Soft-NMS decays the overlapping box score below its original 0.8
    assert 0.0 < d_soft.scores[1] < 0.8


def test_odii_load_wires_m2_options_and_keeps_minimal_factory_compatible(monkeypatch):
    def _pipe_factory(weights=None, device="auto", class_names=None, **kwargs):
        return Pipeline(
            Letterbox(640), _BatchTrackerModel(), YoloNMS(),
            class_names=class_names or ["defect", "scratch"],
            device="cpu", model_output_format="yolo_xywh_obj_cls",
            conf=0.3,
        )

    def _minimal_factory(weights=None, device="auto", class_names=None, **kwargs):
        return {"ok": True}

    odii.register("_test_m2_pipe", _pipe_factory)
    odii.register("_test_m2_minimal", _minimal_factory)
    try:
        assert odii.load("_test_m2_minimal") == {"ok": True}
        p = odii.load(
            "_test_m2_pipe",
            pre_hooks=[ROICrop((100, 50, 300, 250))],
            quality_gate=InputQualityGate(min_std=5.0, action="flag"),
            classes=["defect"],
            exclude_classes=[],
            post_filters=[SizeFilter(min_area=1.0)],
        )
        img = np.full((400, 500, 3), 80, np.uint8)
        d = p(img)
        assert d.labels() == ["defect"]
        assert "quality" in d.meta
        assert d.meta["quality"]["passed"] is False
    finally:
        odii.registry._REGISTRY.pop("_test_m2_pipe", None)
        odii.registry._REGISTRY.pop("_test_m2_minimal", None)
