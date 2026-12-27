import cv2
import numpy as np
import pytest

from odii.pipeline import read_image
from odii.pre import CLAHE, ComposePre, PreHook, ROICrop, Windowing


def test_roi_crop_clamps_zero_copy_and_compose_orders_roi_first():
    img = np.arange(100 * 200 * 3, dtype=np.uint8).reshape(100, 200, 3)
    roi = ROICrop((50, 20, 250, 120))  # extends past (200, 100)
    cropped, offset = roi.crop_with_offset(img)
    assert cropped.shape == (80, 150, 3) and offset == (50.0, 20.0)
    assert np.shares_memory(cropped, img)

    # ComposePre must put ROICrop before CLAHE even if passed second
    comp = ComposePre([CLAHE(), roi])
    assert isinstance(comp.hooks[0], ROICrop)
    out, off = comp.apply(img)
    assert out.shape == (80, 150, 3) and off == (50.0, 20.0)


def test_roi_crop_invalid_empty_raises():
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        ROICrop((60, 0, 100, 50)).crop_with_offset(img)
    with pytest.raises(ValueError):
        ROICrop((10, 20, 10, 30)).crop_with_offset(img)


def test_windowing_percentile_and_level_width_and_16bit_read_image(tmp_path):
    arr16 = np.linspace(0, 65535, 64 * 64, dtype=np.uint16).reshape(64, 64)
    p = tmp_path / "scan16.png"
    cv2.imwrite(str(p), arr16)

    loaded = read_image(p, preserve_depth=True)
    assert loaded.dtype == np.uint16 and loaded.shape == (64, 64)

    # Default preserve_depth=False keeps Phase A 8-bit 3-channel behavior
    loaded_8 = read_image(p)
    assert loaded_8.dtype == np.uint8 and loaded_8.shape == (64, 64, 3)

    out_pct = Windowing(mode="percentile", low=5.0, high=95.0)(loaded)
    assert out_pct.dtype == np.uint8 and out_pct.shape == (64, 64, 3)
    assert out_pct.min() == 0 and out_pct.max() == 255

    out_lw = Windowing(mode="level_width", level=32768.0, width=20000.0)(loaded)
    assert out_lw.dtype == np.uint8 and out_lw.shape == (64, 64, 3)

    with pytest.raises(ValueError):
        Windowing(mode="level_width")  # missing level/width


def test_windowing_edge_cases_constant_and_channel_layouts():
    # Constant intensity -> all zeros uint8 BGR (no zero division / NaN)
    const16 = np.full((32, 32), 12345, dtype=np.uint16)
    out_const = Windowing(mode="percentile")(const16)
    assert out_const.dtype == np.uint8 and out_const.shape == (32, 32, 3)
    assert np.all(out_const == 0)

    # int16 and float32 / float64 2D arrays
    arr_i16 = np.linspace(-1000, 1000, 16 * 16, dtype=np.int16).reshape(16, 16)
    out_i16 = Windowing(mode="percentile")(arr_i16)
    assert out_i16.dtype == np.uint8 and out_i16.shape == (16, 16, 3)

    arr_f32 = np.linspace(0.0, 1.0, 16 * 16, dtype=np.float32).reshape(16, 16)
    out_f32 = Windowing(mode="percentile")(arr_f32)
    assert out_f32.dtype == np.uint8 and out_f32.shape == (16, 16, 3)

    # (H, W, 1) single-channel 3D
    arr_hw1 = np.linspace(0, 65535, 16 * 16, dtype=np.uint16).reshape(16, 16, 1)
    out_hw1 = Windowing(mode="percentile")(arr_hw1)
    assert out_hw1.dtype == np.uint8 and out_hw1.shape == (16, 16, 3)

    # (H, W, 4) 4-channel
    arr_hw4 = np.linspace(0, 65535, 16 * 16 * 4, dtype=np.uint16).reshape(16, 16, 4)
    out_hw4 = Windowing(mode="percentile")(arr_hw4)
    assert out_hw4.dtype == np.uint8 and out_hw4.shape == (16, 16, 3)


def test_read_image_preserve_depth_ndarray_passthrough():
    arr_2d = np.arange(16, dtype=np.uint16).reshape(4, 4)
    out = read_image(arr_2d, preserve_depth=True)
    assert out is arr_2d and out.dtype == np.uint16 and out.shape == (4, 4)

    arr_f32 = np.zeros((4, 4, 3), dtype=np.float32)
    out_f = read_image(arr_f32, preserve_depth=True)
    assert out_f is arr_f32 and out_f.dtype == np.float32


def test_clahe_grayscale_and_bgr_and_caching():
    clahe = CLAHE(clip_limit=2.0, tile_grid_size=(8, 8))
    gray = np.linspace(0, 255, 64 * 64, dtype=np.uint8).reshape(64, 64)
    out_g = clahe(gray)
    assert out_g.dtype == np.uint8 and out_g.shape == (64, 64, 3)
    c1 = clahe._clahe

    bgr = np.stack([gray] * 3, axis=-1)
    out_b = clahe(bgr)
    assert out_b.dtype == np.uint8 and out_b.shape == (64, 64, 3)
    assert clahe._clahe is c1  # cached instance reused


def test_hooks_inherit_prehook_and_expose_to_config():
    hooks = [
        ROICrop((1, 2, 30, 40)),
        Windowing(mode="percentile", low=2.0, high=98.0),
        CLAHE(clip_limit=3.0, tile_grid_size=(4, 4)),
    ]
    for h in hooks:
        assert isinstance(h, PreHook)
        cfg = h.to_config()
        assert isinstance(cfg, dict) and "type" in cfg

    comp = ComposePre(hooks)
    assert isinstance(comp, PreHook)
    comp_cfg = comp.to_config()
    assert comp_cfg["type"] == "ComposePre"
    assert len(comp_cfg["hooks"]) == 3
