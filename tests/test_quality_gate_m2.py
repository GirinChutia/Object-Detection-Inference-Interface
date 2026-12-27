from __future__ import annotations

import subprocess
import sys

import cv2
import numpy as np
import pytest

from odii.pre import InputQualityGate, QualityResult


def test_input_quality_gate_blur_exposure_and_dead_frame():
    # Sharp textured image passes
    rng = np.random.default_rng(42)
    sharp = rng.integers(40, 215, (240, 320, 3), dtype=np.uint8)
    gate = InputQualityGate(
        min_blur=50.0,
        max_dark_ratio=0.5,
        max_bright_ratio=0.5,
        min_std=5.0,
        action="reject",
    )
    res_ok = gate(sharp)
    assert isinstance(res_ok, QualityResult) and res_ok.passed and res_ok.reasons == []
    assert res_ok.to_dict()["passed"] is True

    # Flat black frame fails blur, dark_ratio, and std_dev
    black = np.zeros((240, 320, 3), dtype=np.uint8)
    res_black = gate(black)
    assert not res_black.passed
    assert "blur" in res_black.reasons and "dark" in res_black.reasons and "low_std" in res_black.reasons

    # Over-exposed bright frame fails bright_ratio
    bright = np.full((240, 320, 3), 252, dtype=np.uint8)
    res_bright = gate(bright)
    assert not res_bright.passed and "bright" in res_bright.reasons

    # Heavily blurred image fails blur
    blurred = cv2.GaussianBlur(sharp, (31, 31), 15)
    res_blur = gate(blurred)
    assert not res_blur.passed and "blur" in res_blur.reasons

    with pytest.raises(ValueError, match="action"):
        InputQualityGate(action="invalid")


def test_input_quality_gate_dtypes_and_channels():
    rng = np.random.default_rng(7)
    gate = InputQualityGate(
        min_blur=50.0,
        max_dark_ratio=0.5,
        max_bright_ratio=0.5,
        min_std=5.0,
        max_dim=320,
    )

    # 2D grayscale
    gray_2d = rng.integers(40, 215, (640, 480), dtype=np.uint8)
    res_2d = gate(gray_2d)
    assert res_2d.passed

    # 3D 1-channel
    gray_1ch = gray_2d[:, :, None]
    res_1ch = gate(gray_1ch)
    assert res_1ch.passed

    # 4-channel BGRA
    bgra = np.dstack([gray_2d, gray_2d, gray_2d, np.full_like(gray_2d, 255)])
    res_bgra = gate(bgra)
    assert res_bgra.passed

    # 16-bit image
    img_u16 = (gray_2d.astype(np.uint16)) * 257
    res_u16 = gate(img_u16)
    assert res_u16.passed

    # Float32 in [0, 1]
    img_f32_unit = gray_2d.astype(np.float32) / 255.0
    res_f32_unit = gate(img_f32_unit)
    assert res_f32_unit.passed

    # Float32 in [0, 255]
    img_f32_255 = gray_2d.astype(np.float32)
    res_f32_255 = gate(img_f32_255)
    assert res_f32_255.passed

    # Invalid shape raises ValueError
    with pytest.raises(ValueError, match="shape"):
        gate(np.zeros((10, 10, 2), dtype=np.uint8))


def test_input_quality_gate_12bit_int16_and_nan_inf_float():
    rng = np.random.default_rng(123)
    gate = InputQualityGate(
        min_blur=50.0,
        max_dark_ratio=0.5,
        max_bright_ratio=0.5,
        min_std=5.0,
        max_dim=320,
    )

    # 12-bit uint16 in [0, 4095] (would collapse to <= 15 if right-shifted by 8)
    img_12bit = rng.integers(640, 3440, (480, 640), dtype=np.uint16)
    res_12bit = gate(img_12bit)
    assert res_12bit.passed
    assert res_12bit.dark_ratio < 0.1
    assert res_12bit.std_dev > 10.0

    # Signed int16 CT/medical range [-1000, 3000]
    img_i16 = rng.integers(-1000, 3001, (480, 640), dtype=np.int16)
    res_i16 = gate(img_i16)
    assert res_i16.passed
    assert res_i16.std_dev > 10.0
    assert res_i16.dark_ratio < 0.2 and res_i16.bright_ratio < 0.2

    # Float32 containing NaN / +Inf / -Inf (normalized before cv2.resize)
    img_nan = rng.uniform(40.0, 215.0, (480, 640)).astype(np.float32)
    img_nan[0, 0] = np.nan
    img_nan[0, 1] = np.inf
    img_nan[0, 2] = -np.inf
    res_nan = gate(img_nan)
    assert res_nan.passed
    assert np.isfinite(res_nan.blur_score)
    assert np.isfinite(res_nan.std_dev)


def test_input_quality_gate_to_config_and_torch_free():
    gate = InputQualityGate(
        min_blur=40.0,
        max_dark_ratio=0.4,
        max_bright_ratio=0.3,
        min_std=10.0,
        action="flag",
        max_dim=160,
        dark_threshold=20,
        bright_threshold=235,
    )
    cfg = gate.to_config()
    assert cfg == {
        "type": "InputQualityGate",
        "min_blur": 40.0,
        "max_dark_ratio": 0.4,
        "max_bright_ratio": 0.3,
        "min_std": 10.0,
        "action": "flag",
        "max_dim": 160,
        "dark_threshold": 20,
        "bright_threshold": 235,
    }

    # Verify importing odii.pre.quality does not import torch
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import odii.pre.quality; assert 'torch' not in sys.modules",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
