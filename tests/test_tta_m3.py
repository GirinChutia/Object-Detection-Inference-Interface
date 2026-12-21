"""Tests for M3 Task 2: Native Tensor/Array-Level TTA with Disagreement (odii.enhancers.tta)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

import odii
from odii import Pipeline
from odii.detections import Detections
from odii.post import YoloNMS
from odii.pre import InputQualityGate, Letterbox, ROICrop
from odii.stages import ModelStage, PreprocessMeta, Preprocessor


class _NpCoordPreprocessor(Preprocessor):
    """NumPy-only letterbox-like preprocessor returning NCHW float32 arrays."""

    output_format = "rgb_float01_nchw"
    fixed_size = True

    def __init__(self, size: int = 200, asymmetric_pad: int = 0):
        self.size = size
        self.asymmetric_pad = asymmetric_pad

    def __call__(self, image: np.ndarray, device=None):
        h, w = image.shape[:2]
        if self.asymmetric_pad > 0:
            # Top-left aligned (YOLOX-style): pad only right & bottom
            canvas_h = h + self.asymmetric_pad
            canvas_w = w + self.asymmetric_pad
            canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
            canvas[:h, :w] = image[:, :, ::-1].astype(np.float32) / 255.0
            arr = np.ascontiguousarray(canvas.transpose(2, 0, 1))[None]
            meta = PreprocessMeta((h, w), (canvas_h, canvas_w), (1.0, 1.0), (0.0, 0.0))
            return arr, meta
        return Letterbox(self.size)(image, device)


class _NpFlipAwareModel(ModelStage):
    """Pure-NumPy model finding the bright (>0.8) patch in each NCHW image."""

    input_format = "rgb_float01_nchw"
    output_format = "yolo_xywh_obj_cls"
    is_torch = False

    def __init__(self, score: float = 0.9, drop_batch_indices: set[int] | None = None):
        super().__init__()
        self.batch_sizes: list[int] = []
        self.score = score
        self.drop_batch_indices = drop_batch_indices or set()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        b = x.shape[0]
        self.batch_sizes.append(b)
        out = np.zeros((b, 1, 6), dtype=np.float32)
        for i in range(b):
            if i in self.drop_batch_indices:
                continue
            ys, xs = np.where(x[i, 0] > 0.8)
            if len(xs) > 0:
                x1, x2 = float(xs.min()), float(xs.max() + 1)
                y1, y2 = float(ys.min()), float(ys.max() + 1)
                out[i, 0] = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, self.score, 1.0]
        return out


class _StubDetector:
    """Non-Pipeline Detector stub for fallback-path tests."""

    def __init__(self, score: float = 0.9, class_names=None):
        self.class_names = list(class_names or ["obj", "other"])
        self.conf = 0.5
        self.iou = 0.45
        self.score = score
        self.seen_confs: list[float | None] = []
        self.calls: int = 0
        self.warmup_calls: list[tuple[int, tuple[int, int] | None]] = []

    def warmup(self, n: int = 2, shape: tuple[int, int] | None = None):
        self.warmup_calls.append((n, shape))
        return self

    def __call__(self, image, conf=None, iou=None, batch_size=8):
        self.seen_confs.append(conf)
        if isinstance(image, (list, tuple)):
            return [self._one(im) for im in image]
        self.calls += 1
        return self._one(image)

    def _one(self, im: np.ndarray) -> Detections:
        ys, xs = np.where(im[:, :, 0] > 200)
        if len(xs) == 0:
            return Detections.empty(self.class_names)
        return Detections(
            [[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]],
            [self.score],
            [0],
            self.class_names,
        )


def test_tta_batches_flips_in_one_forward_pass_and_inverts_coords():
    torch = pytest.importorskip("torch")

    class _FlipAwareModel(torch.nn.Module):
        """Finds the bright 20x20 patch in the preprocessed NCHW tensor and emits a box for it."""

        def __init__(self):
            super().__init__()
            self.batch_sizes = []

        def forward(self, x):
            b = x.shape[0]
            self.batch_sizes.append(b)
            out = torch.zeros(b, 1, 6, device=x.device)
            for i in range(b):
                mask = x[i, 0] > 0.8
                ys, xs = torch.where(mask)
                if len(xs) > 0:
                    x1, x2 = xs.min().float(), xs.max().float() + 1
                    y1, y2 = ys.min().float(), ys.max().float() + 1
                    out[i, 0] = torch.tensor(
                        [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, 0.9, 1.0],
                        device=x.device,
                    )
            return out

    mod = _FlipAwareModel()
    p = Pipeline(
        Letterbox(200),
        mod,
        YoloNMS(),
        class_names=["obj"],
        device="cpu",
        model_output_format="yolo_xywh_obj_cls",
    )
    img = np.zeros((200, 200, 3), np.uint8)
    img[20:40, 30:50] = 255  # asymmetric top-left patch

    tta_det = odii.tta(p, flips=("h", "v"), scales=(1.0,))
    dets = tta_det(img, conf=0.5)
    assert mod.batch_sizes == [3]  # orig + hflip + vflip in ONE forward pass!
    assert len(dets) == 1 and dets.labels() == ["obj"]
    np.testing.assert_allclose(dets.xyxy[0], [30, 20, 50, 40], atol=2.0)
    assert dets.disagreement is not None and dets.disagreement[0] < 0.15


def test_nested_tiled_wrapping_tta_propagates_inner_conf():
    torch = pytest.importorskip("torch")

    class _FlipAwareModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.batch_sizes = []

        def forward(self, x):
            b = x.shape[0]
            self.batch_sizes.append(b)
            out = torch.zeros(b, 1, 6, device=x.device)
            for i in range(b):
                mask = x[i, 0] > 0.8
                ys, xs = torch.where(mask)
                if len(xs) > 0:
                    x1, x2 = xs.min().float(), xs.max().float() + 1
                    y1, y2 = ys.min().float(), ys.max().float() + 1
                    out[i, 0] = torch.tensor(
                        [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, 0.9, 1.0],
                        device=x.device,
                    )
            return out

    mod = _FlipAwareModel()
    p = Pipeline(
        Letterbox(200),
        mod,
        YoloNMS(),
        class_names=["obj"],
        device="cpu",
        model_output_format="yolo_xywh_obj_cls",
    )
    img = np.zeros((300, 300, 3), np.uint8)
    img[20:40, 30:50] = 255
    nested = odii.tiled(odii.tta(p, flips=("h",)), tile_size=200, overlap=0.2, full_image=False)
    dets = nested(img, conf=0.6)
    assert len(dets) == 1
    np.testing.assert_allclose(dets.xyxy[0], [30, 20, 50, 40], atol=3.0)


def test_tta_numpy_fast_path_and_disagreement_on_partial_detection():
    mod = _NpFlipAwareModel(score=0.9, drop_batch_indices={1})  # hflip misses object
    p = Pipeline(_NpCoordPreprocessor(200), mod, YoloNMS(), class_names=["obj"])
    img = np.zeros((200, 200, 3), np.uint8)
    img[20:40, 30:50] = 255

    tta_det = odii.tta(p, flips=("h", "v"), scales=(1.0,))
    dets = tta_det(img, conf=0.5)
    assert mod.batch_sizes == [3]
    assert len(dets) == 1
    np.testing.assert_allclose(dets.xyxy[0], [30, 20, 50, 40], atol=2.0)
    # Only 2 of 3 passes agree -> score = 0.9 * 2/3 = 0.6, disagreement >= 0.5 * (1 - 2/3)
    assert dets.scores[0] == pytest.approx(0.6, abs=1e-4)
    assert dets.disagreement is not None
    assert dets.disagreement[0] >= 0.16


def test_tta_asymmetric_padding_inverts_without_clipping():
    mod = _NpFlipAwareModel(score=0.9)
    p = Pipeline(_NpCoordPreprocessor(asymmetric_pad=64), mod, YoloNMS(), class_names=["obj"])
    img = np.zeros((100, 100, 3), np.uint8)
    img[10:30, 5:25] = 255  # near left/top edge -> lands in pad region when flipped

    tta_det = odii.tta(p, flips=("h", "v"), scales=(1.0,))
    dets = tta_det(img, conf=0.5)
    assert mod.batch_sizes == [3]
    assert len(dets) == 1
    np.testing.assert_allclose(dets.xyxy[0], [5, 10, 25, 30], atol=1.5)
    assert dets.disagreement is not None and dets.disagreement[0] < 0.05


def test_tta_multiscale_inverts_scale_accurately():
    mod = _NpFlipAwareModel(score=0.9)
    p = Pipeline(Letterbox(200), mod, YoloNMS(), class_names=["obj"])
    img = np.zeros((200, 200, 3), np.uint8)
    img[40:80, 60:100] = 255

    tta_det = odii.tta(p, flips=("h",), scales=(0.5, 1.0, 1.5))
    dets = tta_det(img, conf=0.5)
    assert mod.batch_sizes == [2, 2, 2]  # one batched flip pass per scale
    assert len(dets) == 1
    np.testing.assert_allclose(dets.xyxy[0], [60, 40, 100, 80], atol=3.0)
    assert dets.disagreement is not None and dets.disagreement[0] < 0.15


def test_tta_fallback_path_for_stub_and_nested_tiled():
    stub = _StubDetector(score=0.8)
    img = np.zeros((200, 200, 3), np.uint8)
    img[20:40, 30:50] = 255

    tta_det = odii.tta(stub, flips=("h", "v"), scales=(1.0,))
    dets = tta_det(img, conf=0.5)
    assert stub.calls == 3
    assert all(c == pytest.approx(0.1) for c in stub.seen_confs)
    assert len(dets) == 1
    np.testing.assert_allclose(dets.xyxy[0], [30, 20, 50, 40], atol=1.0)

    # Nested odii.tta(odii.tiled(stub)) propagates _inner_conf to TiledPipeline
    stub2 = _StubDetector(score=0.85)
    nested = odii.tta(
        odii.tiled(stub2, tile_size=150, overlap=0.2, full_image=False),
        flips=("h",),
        scales=(1.0,),
        inner_conf=0.05,
    )
    dets2 = nested(img, conf=0.5)
    assert len(dets2) == 1
    np.testing.assert_allclose(dets2.xyxy[0], [30, 20, 50, 40], atol=2.0)
    assert all(c == pytest.approx(0.05) for c in stub2.seen_confs)


def test_tta_fallback_when_pipeline_has_roi_or_quality_gate():
    img = np.zeros((200, 200, 3), np.uint8)
    img[60:80, 70:90] = 255

    mod_roi = _NpFlipAwareModel(score=0.9)
    p_roi = Pipeline(
        Letterbox(200),
        mod_roi,
        YoloNMS(),
        class_names=["obj"],
        pre_hooks=[ROICrop((40, 40, 160, 160))],
    )
    dets_roi = odii.tta(p_roi, flips=("h",))(img, conf=0.5)
    # Fallback runs image-level passes (batch_size=1 each)
    assert mod_roi.batch_sizes == [1, 1]
    assert len(dets_roi) == 1
    np.testing.assert_allclose(dets_roi.xyxy[0], [70, 60, 90, 80], atol=2.0)

    mod_qg = _NpFlipAwareModel(score=0.9)
    p_qg = Pipeline(
        Letterbox(200),
        mod_qg,
        YoloNMS(),
        class_names=["obj"],
        quality_gate=InputQualityGate(min_std=0.0, action="flag"),
    )
    dets_qg = odii.tta(p_qg, flips=("h",))(img, conf=0.5)
    assert mod_qg.batch_sizes == [1, 1]
    assert len(dets_qg) == 1


@pytest.mark.parametrize("merge", ["wbf", "nms", "soft_nms", "diou_nms"])
def test_tta_merge_methods(merge: str):
    mod = _NpFlipAwareModel(score=0.9)
    p = Pipeline(Letterbox(200), mod, YoloNMS(), class_names=["obj"])
    img = np.zeros((200, 200, 3), np.uint8)
    img[20:40, 30:50] = 255

    dets = odii.tta(p, flips=("h", "v"), merge=merge)(img, conf=0.5)
    assert len(dets) == 1
    np.testing.assert_allclose(dets.xyxy[0], [30, 20, 50, 40], atol=2.0)
    if merge == "wbf":
        assert dets.disagreement is not None
    else:
        assert dets.disagreement is None


def test_tta_validation_dedup_list_warmup_and_per_class_conf():
    stub = _StubDetector(score=0.7)
    tta_det = odii.tta(stub, flips=("h", "h", "v"), scales=(1.0,))
    assert tta_det.flips == ("h", "v")
    assert tta_det.class_names == ["obj", "other"]
    assert tta_det.warmup(n=2, shape=(320, 320)) is tta_det
    assert stub.warmup_calls == [(2, (320, 320))]
    assert tta_det([]) == []

    img = np.zeros((200, 200, 3), np.uint8)
    img[20:40, 30:50] = 255
    assert len(tta_det(img, conf={"obj": 0.6, "other": 0.9})) == 1
    assert len(tta_det(img, conf={"obj": 0.8, "other": 0.1})) == 0

    with pytest.raises(ValueError, match="flips"):
        odii.tta(stub, flips=("x",))
    with pytest.raises(ValueError, match="scales"):
        odii.tta(stub, scales=())
    with pytest.raises(ValueError, match="scales"):
        odii.tta(stub, scales=(1.0, 0.0))
    with pytest.raises(ValueError, match="scales"):
        odii.tta(stub, scales=(-0.5,))
    with pytest.raises(ValueError, match="merge"):
        odii.tta(stub, merge="bogus")
    with pytest.raises(ValueError, match="inner_conf"):
        odii.tta(stub, inner_conf=1.2)


def test_nested_tiled_tta_propagates_outer_inner_conf_to_pipeline():
    class _SpyYoloNMS(YoloNMS):
        def __init__(self):
            super().__init__()
            self.seen_confs: list[float] = []

        def post_batch(self, raw, metas, conf, iou):
            self.seen_confs.append(float(conf))
            return super().post_batch(raw, metas, conf, iou)

    mod = _NpFlipAwareModel(score=0.9)
    spy_post = _SpyYoloNMS()
    p = Pipeline(Letterbox(200), mod, spy_post, class_names=["obj"])
    img = np.zeros((300, 300, 3), np.uint8)
    img[20:40, 30:50] = 255

    nested = odii.tiled(
        odii.tta(p, flips=("h",), inner_conf=0.3),
        tile_size=200,
        overlap=0.2,
        full_image=False,
        inner_conf=0.05,
    )
    dets = nested(img, conf=0.6)
    assert len(dets) == 1
    assert spy_post.seen_confs
    assert all(c == pytest.approx(0.05) for c in spy_post.seen_confs)


def test_tta_import_is_torch_free():
    code = (
        "import sys, odii; "
        "_ = odii.tta; "
        "import odii.enhancers.tta; "
        "assert 'torch' not in sys.modules, 'torch was imported!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
