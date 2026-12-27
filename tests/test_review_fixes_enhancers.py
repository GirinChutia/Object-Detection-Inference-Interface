"""Regression tests for code-review findings in the TTA / tiled / ensemble enhancers."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

import odii
from odii import Pipeline
from odii.detections import Detections
from odii.eval.diff import compare_detections
from odii.post import SizeFilter, YoloNMS, ZoneFilter
from odii.pre import Letterbox, PreHook, ROICrop, Windowing
from odii.stages import ModelStage, PreprocessMeta, Preprocessor


class _PatchModel(ModelStage):
    """Boxes the bright patch of each NCHW image."""

    is_torch = False

    def __init__(self):
        super().__init__(input_format="rgb_float01_nchw", output_format="yolo_xywh_obj_cls")
        self.shapes: list[tuple] = []

    def __call__(self, x):
        self.shapes.append(x.shape)
        out = np.zeros((x.shape[0], 1, 6), np.float32)
        for i in range(x.shape[0]):
            ys, xs = np.where(x[i, 0] > 0.8)
            if len(xs):
                x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
                out[i, 0] = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, 0.9, 1.0]
        return out


def _pipe(**kwargs):
    return Pipeline(Letterbox(192), _PatchModel(), YoloNMS(), class_names=["obj"], **kwargs)


def _image(x0, y0, size=20, shape=(200, 200)):
    img = np.zeros((*shape, 3), np.uint8)
    img[y0 : y0 + size, x0 : x0 + size] = 255
    return img


def _assert_one(dets, box, score=0.9):
    assert len(dets) == 1
    np.testing.assert_allclose(dets.xyxy[0], box, atol=3.0)
    assert dets.scores[0] == pytest.approx(score, abs=1e-5)


# 7 -----------------------------------------------------------------------------


def test_tta_applies_roi_once_in_original_coordinates():
    # a flipped view would put the patch outside this ROI if it were re-applied
    pipe = _pipe(pre_hooks=[ROICrop((0, 0, 100, 200))])
    _assert_one(odii.tta(pipe, flips=("h",))(_image(10, 60)), [10, 60, 30, 80])
    assert len(pipe.pre_hooks.hooks) == 1  # not mutated


@pytest.mark.parametrize("flt", [
    ZoneFilter([[(300, 0), (400, 0), (400, 200), (300, 200)]]),
    ZoneFilter([[(300, 0), (400, 0), (400, 200), (300, 200)]], mode="all"),
])
@pytest.mark.parametrize("wrap", [
    lambda p: odii.tiled(p, tile_size=200, full_image=False),
    lambda p: odii.tta(p, flips=("h",)),
    lambda p: odii.tiled(odii.tta(p), tile_size=200, full_image=False),
])
def test_zone_filter_runs_in_original_coordinates(wrap, flt):
    pipe = _pipe(post_filters=[flt])
    det = wrap(pipe)
    img = _image(340, 60, shape=(200, 400))
    for out in (det(img), det([img])[0]):
        _assert_one(out, [340, 60, 360, 80])
    assert pipe.post_filters == (flt,)


def test_size_filter_uses_original_pixels_and_custom_hook_runs_once():
    class Spy(PreHook):
        def __init__(self):
            self.shapes = []

        def __call__(self, image):
            self.shapes.append(image.shape)
            return image

    spy = Spy()
    pipe = _pipe(pre_hooks=[spy], post_filters=[SizeFilter(min_width=15, max_width=25)])
    det = odii.tta(pipe, flips=("h",), scales=(1.0, 2.0))
    _assert_one(det(_image(30, 60)), [30, 60, 50, 80])
    assert spy.shapes == [(200, 200, 3)]


def test_ensemble_members_with_different_filters_cannot_be_wrapped():
    ens = odii.ensemble([_pipe(post_filters=[SizeFilter(min_area=1)]), _pipe()])
    with pytest.raises(ValueError, match="same pre_hooks"):
        odii.tta(ens)(_image(10, 10))
    same = odii.ensemble([_pipe(pre_hooks=[ROICrop((0, 0, 100, 200))]) for _ in range(2)])
    _assert_one(odii.tta(same)(_image(10, 60)), [10, 60, 30, 80])


# 8 -----------------------------------------------------------------------------


def test_tta_scales_change_the_network_input():
    pipe = _pipe()
    det = odii.tta(pipe, flips=(), scales=(1.0, 0.5, 1.5))
    _assert_one(det(_image(40, 40, size=40)), [40, 40, 80, 80])
    assert [s[2] for s in pipe.model.shapes] == [192, 96, 288]
    assert pipe.pre.size == 192

    nested = _pipe()
    odii.tta(odii.tiled(nested, tile_size=200), flips=(), scales=(0.5,))(_image(40, 40))
    assert nested.model.shapes[0][2] == 96


def test_tta_scales_rejects_what_cannot_be_resized():
    class Custom(Preprocessor):
        output_format = "rgb_float01_nchw"

        def __call__(self, image, device=None):
            return image.transpose(2, 0, 1)[None], PreprocessMeta(image.shape[:2], (1, 1))

    with pytest.raises(ValueError, match="input size"):
        odii.tta(Pipeline(Custom(), _PatchModel(), YoloNMS(), class_names=["a"]), scales=(2.0,))

    class Fixed(_PatchModel):
        session = type("S", (), {"get_inputs": lambda self: [
            type("I", (), {"shape": ["batch", 3, 192, 192]})()
        ]})()

    with pytest.raises(ValueError, match="fixed"):
        odii.tta(Pipeline(Letterbox(192), Fixed(), YoloNMS(), class_names=["a"]), scales=(2.0,))


# 9 -----------------------------------------------------------------------------


def test_ensemble_weights_only_members_that_know_the_class():
    def member(names):
        def det(image, conf=None, iou=None, batch_size=8):
            return Detections([[0, 0, 9, 9]], [0.8], [0], names)

        det.class_names = names
        return det

    out = odii.ensemble([member(["cat"]), member(["dog"])], weights=[1.0, 3.0])(_image(0, 0))
    assert out.scores.tolist() == pytest.approx([0.8, 0.8])
    assert out.disagreement.tolist() == pytest.approx([0.0, 0.0])


# 12 ----------------------------------------------------------------------------


@pytest.mark.parametrize("wrap", [
    lambda p: odii.tta(p),
    lambda p: odii.tiled(p, tile_size=200),
    lambda p: odii.ensemble([p, p]),
])
def test_16bit_paths_keep_depth(tmp_path, wrap):
    # visible only if all 16 bits survive: IMREAD_COLOR maps both values to 3 or less
    img = np.zeros((200, 200), np.uint16)
    img[60:80, 70:90] = 900
    path = str(tmp_path / "x.png")
    assert cv2.imwrite(path, img)
    window = Windowing(mode="level_width", level=450, width=900)
    _assert_one(wrap(_pipe(pre_hooks=[window]))(path), [70, 60, 90, 80])
    with pytest.raises(ValueError, match="Windowing"):
        wrap(_pipe())(path)
    with pytest.raises(ValueError, match="Windowing"):
        odii.bench(wrap(_pipe()), path, runs=1, warmup=0)
    odii.bench(wrap(_pipe(pre_hooks=[window])), path, runs=1, warmup=0)


# 8, real models -----------------------------------------------------------------


@pytest.mark.weights
@pytest.mark.parametrize("name, weight", [
    ("yolox-s", "yolox_s.pth"), ("yolov3", "yolov3.weights"), ("yolov4", "yolov4.weights"),
    ("yolov7", "v7.pt"), ("yolov9-t", "v9-t.pt"),
])
def test_tta_scales_with_real_models(weights_dir, name, weight):
    from pathlib import Path

    img = cv2.imread(str(next(iter(sorted((Path(__file__).parent / "images").glob("*.jpg"))))))
    pipe = odii.load(name, weights=weights_dir / weight, device="cpu")
    base = pipe(img)
    assert len(base)
    for scale in (0.75, 1.25):
        out = odii.tta(pipe, flips=(), scales=(scale,))(img)
        matched = compare_detections(base, out, 0.5)
        assert matched["matched"] >= 0.5 * len(base), (scale, matched)


# variable-size preprocessing (Faster R-CNN) -------------------------------------


class _PatchRCNN(ModelStage):
    """Boxes the bright patch of each image as (scores, boxes) of one proposal."""

    is_torch = False

    def __init__(self):
        super().__init__(input_format="rgb_imagenet_nchw",
                         output_format="fasterrcnn_scores_boxes")
        self.shapes: list[tuple] = []

    def __call__(self, x):
        self.shapes.append(x.shape)
        scores = np.zeros((x.shape[0], 1, 2), np.float32)
        boxes = np.zeros((x.shape[0], 1, 2, 4), np.float32)
        for i in range(x.shape[0]):
            ys, xs = np.where(x[i, 0] > 1.5)
            scores[i, 0, 1] = 0.9
            boxes[i, 0, 1] = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
        return scores, boxes


@pytest.mark.parametrize("shape", [(200, 200), (190, 200), (130, 310)])  # padded or not
def test_tta_flips_and_scales_shortest_edge_resize(shape):
    from odii.models.fasterrcnn import FasterRCNNPostprocessor, ShortestEdgeResize

    pipe = Pipeline(ShortestEdgeResize(192, 384), _PatchRCNN(), FasterRCNNPostprocessor(1),
                    class_names=["obj"])
    det = odii.tta(pipe, flips=("h", "v"), scales=(1.0, 0.5, 1.5))
    _assert_one(det(_image(40, 60, shape=shape)), [40, 60, 60, 80])
    assert [s[0] for s in pipe.model.shapes] == [3, 3, 3]
    heights = [s[2] for s in pipe.model.shapes]
    assert heights[1] < heights[0] < heights[2]
    assert (pipe.pre.size, pipe.pre.max_size) == (192, 384)  # not mutated
