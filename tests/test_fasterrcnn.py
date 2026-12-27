"""The built-in torchvision Faster R-CNN family.

Without weights, seeded random torchvision models stand in for trained ones.
"""

from __future__ import annotations

import argparse
import copy
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from odii.eval.diff import compare_detections
from odii.models._catalog import FASTERRCNN_VARIANTS
from odii.models._detr_checkpoints import COCO_IDS
from odii.models.fasterrcnn import FasterRCNNPostprocessor, ShortestEdgeResize
from odii.pipeline import load_coco_names
from odii.stages import PreprocessMeta
from odii.weights import load_checkpoint

torch = pytest.importorskip("torch")
detection = pytest.importorskip("torchvision.models.detection")
from torchvision.models import _api as torchvision_api
from torchvision.models.detection.transform import GeneralizedRCNNTransform

import odii

IMAGES = Path(__file__).parent / "images"
PHOTOS = ("test_image.jpg", "crowded_474028.jpg", "portrait_303818.jpg")


@pytest.fixture(autouse=True)
def _no_downloads(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("tried to download weights")

    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", refuse)
    monkeypatch.setattr(torch.hub, "download_url_to_file", refuse)
    monkeypatch.setattr(torchvision_api, "load_state_dict_from_url", refuse)


# -- preprocessing ----------------------------------------------------------------------------


@pytest.mark.parametrize("shape,resized,padded", [
    ((480, 640), (800, 1066), (800, 1088)),
    ((640, 480), (1066, 800), (1088, 800)),
    ((800, 800), (800, 800), (800, 800)),
    ((333, 500), (800, 1201), (800, 1216)),
    ((1000, 3000), (444, 1333), (448, 1344)),  # limited by max_size
    ((1, 2000), (1, 1333), (32, 1344)),  # a side never drops to 0
])
def test_resize_and_padding(shape, resized, padded):
    image = np.full((*shape, 3), 200, np.uint8)
    x, meta = ShortestEdgeResize()(image)
    (h, w), (new_h, new_w) = shape, resized
    assert x.shape == (1, 3, *padded) and x.dtype == np.float32
    assert meta.orig_size == shape and meta.input_size == padded and meta.pad == (0.0, 0.0)
    assert meta.ratio == (new_w / w, new_h / h)
    assert np.all(x[0, :, new_h:, :] == 0) and np.all(x[0, :, :, new_w:] == 0)
    assert np.all(x[0, :, :new_h, :new_w] != 0)


def test_setting_size_scales_max_size():
    pre = ShortestEdgeResize()
    assert (pre.size, pre.max_size, pre.fixed_size) == (800, 1333, False)
    other = copy.copy(pre)
    other.size = 400
    assert (other.max_size, pre.size, pre.max_size) == (666.5, 800, 1333)
    other.size = 800
    assert other.max_size == 1333
    small = ShortestEdgeResize(320, 640)
    small.size = 160
    assert small.max_size == 320
    for bad in (0, 1.5, (640, 640)):
        with pytest.raises(ValueError, match="shorter side"):
            pre.size = bad


@pytest.mark.parametrize("size,max_size", [(800, 1333), (320, 640)])
@pytest.mark.parametrize("shape", [(480, 640), (641, 479), (300, 1300), (95, 97)])
def test_preprocessor_matches_torchvision(size, max_size, shape):
    image = np.random.default_rng(0).integers(0, 256, (*shape, 3), np.uint8)
    transform = GeneralizedRCNNTransform(size, max_size, [0.485, 0.456, 0.406],
                                         [0.229, 0.224, 0.225]).eval()
    stock, _ = transform([_tensor(image)])
    x, meta = ShortestEdgeResize(size, max_size)(image)
    assert x.shape == tuple(stock.tensors.shape)
    new_h, new_w = stock.image_sizes[0]
    assert meta.ratio == (new_w / shape[1], new_h / shape[0])
    # cv2 and torch round the bilinear weights differently; one 8-bit step is about 0.017
    np.testing.assert_allclose(x, stock.tensors.numpy(), atol=1e-3)


def test_pre_batch_of_one_shape_is_one_tensor():
    images = [np.zeros((60, 80, 3), np.uint8)] * 3
    batch, metas = ShortestEdgeResize(64, 128).pre_batch(images)
    assert batch.shape == (3, 3, 64, 96) and len(metas) == 3


# -- postprocessing ---------------------------------------------------------------------------


def _raw(entries, proposals=4, classes=3):
    """(scores, boxes) for one image from {(proposal, column): (score, box)}."""
    scores = np.zeros((1, proposals, classes), np.float32)
    boxes = np.zeros((1, proposals, classes, 4), np.float32)
    for (k, c), (score, box) in entries.items():
        scores[0, k, c], boxes[0, k, c] = score, box
    return scores, boxes


def _meta(ratio=(1.0, 1.0), orig=(100, 100)):
    return PreprocessMeta(orig, (128, 128), ratio)


def test_conf_and_iou_take_effect():
    post = FasterRCNNPostprocessor(2)
    raw = _raw({(0, 1): (0.9, [0, 0, 10, 10]), (1, 1): (0.8, [0, 0, 10, 6]),  # IoU 0.6
                (2, 1): (0.04, [50, 50, 60, 60])})
    assert post(raw, _meta(), 0.05, 0.5).scores.tolist() == pytest.approx([0.9])
    assert post(raw, _meta(), 0.03, 0.7).scores.tolist() == pytest.approx([0.9, 0.8, 0.04])
    assert len(post(raw, _meta(), 0.95, 0.5)) == 0


def test_background_classes_and_tiny_boxes():
    post = FasterRCNNPostprocessor(2)
    raw = _raw({
        (0, 0): (0.99, [0, 0, 90, 90]),  # background
        (1, 1): (0.6, [10, 10, 20, 20]), (1, 2): (0.7, [10, 10, 20, 20]),  # one proposal
        (2, 1): (0.8, [30, 30, 30.005, 40]), (3, 2): (0.8, [30, 30, 40, 30]),  # too thin
    })
    det = post(raw, _meta(), 0.05, 0.5)
    assert det.scores.tolist() == pytest.approx([0.7, 0.6])
    assert det.class_ids.tolist() == [1, 0]


def test_class_ids_select_columns_and_renumber():
    post = FasterRCNNPostprocessor(2, class_ids=[2, 5])
    raw = _raw({(0, 1): (0.9, [0, 0, 9, 9]), (1, 5): (0.8, [20, 20, 30, 30]),
                (2, 2): (0.7, [40, 40, 50, 50])}, classes=6)
    det = post(raw, _meta(), 0.05, 0.5)
    assert det.class_ids.tolist() == [1, 0]
    np.testing.assert_array_equal(det.xyxy, [[20, 20, 30, 30], [40, 40, 50, 50]])
    with pytest.raises(ValueError, match="class_ids"):
        FasterRCNNPostprocessor(3, class_ids=[1])


def test_max_dets_ratio_and_clipping():
    post = FasterRCNNPostprocessor(1, max_dets=2)
    raw = _raw({(i, 1): (0.5 + i / 10, [30 * i, 0, 30 * i + 20, 260]) for i in range(4)},
               classes=2)
    det = post(raw, _meta(ratio=(0.5, 2.0), orig=(100, 150)), 0.05, 0.5)
    assert det.scores.tolist() == pytest.approx([0.8, 0.7])
    np.testing.assert_allclose(det.xyxy, [[150, 0, 150, 100], [120, 0, 150, 100]])


def test_nan_never_passes():
    post = FasterRCNNPostprocessor(2)
    raw = _raw({(0, 1): (np.nan, [0, 0, 9, 9]), (1, 1): (0.9, [np.nan, 0, 9, 9]),
                (2, 2): (0.8, [20, 20, 30, 30])})
    det = post(raw, _meta(), 0.0, 0.5)
    assert det.scores.tolist() == pytest.approx([0.8])  # rejected proposals score 0


def test_torch_and_numpy_inputs_are_equal():
    rng = np.random.default_rng(0)
    scores = rng.random((2, 30, 4), np.float32)
    boxes = rng.random((2, 30, 4, 4), np.float32) * 50
    boxes[..., 2:] += boxes[..., :2]
    post = FasterRCNNPostprocessor(3)
    metas = [_meta(), _meta((2.0, 2.0))]
    from_numpy = post.post_batch((scores, boxes), metas, 0.3, 0.5)
    from_torch = post.post_batch((torch.from_numpy(scores), torch.from_numpy(boxes)), metas,
                                 0.3, 0.5)
    single = post((scores[1:], boxes[1:]), metas[1], 0.3, 0.5)
    assert len(from_numpy[0]) and len(from_numpy[1])
    for a, b in zip([*from_numpy, from_numpy[1]], [*from_torch, single]):
        np.testing.assert_array_equal(a.xyxy, b.xyxy)
        np.testing.assert_array_equal(a.scores, b.scores)
        np.testing.assert_array_equal(a.class_ids, b.class_ids)


# -- against torchvision, with random weights -------------------------------------------------


def _tensor(bgr):
    return torch.from_numpy(np.ascontiguousarray(bgr[:, :, ::-1])).permute(2, 0, 1).float() / 255


def _model(variant, rows, seed=0):
    torch.manual_seed(seed)
    builder = getattr(detection, FASTERRCNN_VARIANTS[variant]["builder"])
    return builder(weights=None, weights_backbone=None, num_classes=rows).eval()


def _save(path, doc):
    torch.save(doc, path)
    return path


def _photo(height, width, name=PHOTOS[0]):
    return cv2.resize(cv2.imread(str(IMAGES / name)), (width, height))


def _assert_same(a, b, box=0.01, score=1e-4, classes=None):
    """``b`` as (boxes, scores, class ids) or Detections matches the Detections ``a``."""
    boxes, scores, cls = b if isinstance(b, tuple) else (b.xyxy, b.scores, b.class_ids)
    assert len(a) == len(scores)
    free = np.ones(len(scores), bool)
    for i in range(len(a)):
        distance = np.abs(boxes - a.xyxy[i]).max(axis=1)
        distance[~free | (cls != a.class_ids[i])] = np.inf
        j = int(distance.argmin())
        assert distance[j] <= box and abs(scores[j] - a.scores[i]) <= score
        free[j] = False


def _stock_detections(model, image, ids):
    with torch.inference_mode():
        out = model([_tensor(image)])[0]
    renumber = {c: i for i, c in enumerate(ids)}
    cls = np.array([renumber[int(c)] for c in out["labels"]], np.int64)
    return out["boxes"].numpy(), out["scores"].numpy(), cls


def _rescale_output(model, layer, std, image):
    """Scale a layer so that what it gives on `image` has about this standard deviation."""
    seen = []
    hook = layer.register_forward_hook(lambda _m, _i, out: seen.append(out.flatten()))
    model([image])
    hook.remove()
    factor = std / torch.cat(seen).std()
    layer.weight *= factor
    layer.bias *= factor


def _make_usable(model):
    """Turn random weights into a model whose detections have distinct scores.

    Without this the features are all about zero or very large, the scores tie, and which
    detections are kept is arbitrary.
    """
    image = _tensor(_photo(256, 320))
    norms = [m for m in model.backbone.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for m in norms:
        m.reset_running_stats()
        m.momentum = None  # the running statistics become those of this one batch
        m.train()
    with torch.no_grad():
        model.backbone(image[None])
        model.eval()
        head, predictor = model.rpn.head, model.roi_heads.box_predictor
        for layer, std in ((head.cls_logits, 1.0), (head.bbox_pred, 0.1),
                           (predictor.cls_score, 2.0), (predictor.bbox_pred, 0.5)):
            _rescale_output(model, layer, std, image)


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """(torchvision model, ODII pipeline) with the same random weights, 3 classes."""
    model = _model("mobilenet-320", 4)
    _make_usable(model)
    path = _save(tmp_path_factory.mktemp("frcnn") / "small_320.pth", model.state_dict())
    det = odii.load("fasterrcnn-mobilenet-320", weights=path, class_names=["a", "b", "c"],
                    device="cpu", size=160)
    model.transform.min_size, model.transform.max_size = (160,), 320
    return model, det


# These images are already at the network's input size. On a resized image cv2 and torch differ by
# rounding, which is enough to flip an NMS decision of a random model; the resize has its own test.
@pytest.mark.parametrize("shape", [(160, 266), (230, 160), (160, 300)])
def test_random_model_equals_torchvision(small, shape):
    model, det = small
    image = _photo(*shape)
    result = det(image, conf=0.05, iou=0.5)
    assert len(result) > 0
    _assert_same(result, _stock_detections(model, image, [1, 2, 3]))


def test_random_r50_equals_torchvision(tmp_path):
    model = _model("r50", 4)
    _make_usable(model)
    det = odii.load("fasterrcnn-r50", weights=_save(tmp_path / "a.pth", model.state_dict()),
                    class_names=["a", "b", "c"], device="cpu")
    det.pre = ShortestEdgeResize(256, 384)
    model.transform.min_size, model.transform.max_size = (256,), 384
    image = _photo(256, 333)
    result = det(image, conf=0.05, iou=0.5)
    assert len(result) > 0
    _assert_same(result, _stock_detections(model, image, [1, 2, 3]))


@pytest.mark.parametrize("shapes", [
    [(120, 200)] * 3,
    [(120, 200), (200, 120), (150, 150)],
    [(120, 190), (120, 188)],  # different sizes that pad to the same tensor shape
])
def test_batches_equal_one_image_at_a_time(small, shapes):
    _, det = small
    images = [_photo(h, w, PHOTOS[i]) for i, (h, w) in enumerate(shapes)]
    if shapes == [(120, 190), (120, 188)]:
        first, second = (det.pre(i)[0].shape for i in images)
        assert first == second
    batched = det(images, conf=0.05, iou=0.5)
    for image, result in zip(images, batched):
        single = det(image, conf=0.05, iou=0.5)
        assert len(single) > 0
        # On x86-64 CPU (oneDNN), batched vs single Conv2d rounding (~1e-5) can flip a few
        # near-tied RPN/final NMS or top-100 boundary detections of a random-weight model.
        m = compare_detections(single, result, iou_match=0.5)
        assert m["matched"] >= int(0.92 * max(len(single), len(result)))
        assert m["mean_iou"] > 0.97
        assert abs(m["mean_score_delta"]) < 0.01


def test_batched_rpn_nms_and_image_sizes_are_exact(small):
    _, det = small
    net = det.model.module
    images = [_photo(120, 190, PHOTOS[0]), _photo(120, 188, PHOTOS[1])]
    batch, _ = det.pre.pre_batch(images)
    image_h, image_w = net._image_sizes(torch.from_numpy(batch))
    expected_h, expected_w = zip(*(det.pre.resized_shape(*im.shape[:2]) for im in images))
    assert image_h.tolist() == list(expected_h)
    assert image_w.tolist() == list(expected_w)

    # Identical overlapping boxes in both images and levels must stay isolated per (image, level).
    boxes = torch.tensor([
        [[10.0, 10.0, 50.0, 50.0], [11.0, 11.0, 50.0, 50.0], [10.0, 10.0, 50.0, 50.0]],
        [[10.0, 10.0, 50.0, 50.0], [11.0, 11.0, 50.0, 50.0], [10.0, 10.0, 50.0, 50.0]],
    ])
    scores = torch.tensor([[0.9, 0.8, 0.7], [0.6, 0.5, 0.4]])
    levels = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    kept = net._nms_per_level(boxes, scores, levels, span=100)
    assert kept.tolist() == [[True, False, True], [True, False, True]]


# -- build() ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def states():
    """A random state dict of each backbone, with 3 classes."""
    return {v: _model(v, 4).state_dict() for v in ("r50", "r50v2", "mobilenet")}


def _with_rows(state, rows):
    state = dict(state)
    head = "roi_heads.box_predictor."
    state[head + "cls_score.weight"] = torch.zeros(rows, 1024)
    state[head + "cls_score.bias"] = torch.zeros(rows)
    state[head + "bbox_pred.weight"] = torch.zeros(rows * 4, 1024)
    state[head + "bbox_pred.bias"] = torch.zeros(rows * 4)
    return state


def _load(tmp_path, doc, variant="mobilenet", **kwargs):
    kwargs.setdefault("device", "cpu")
    path = _save(tmp_path / "a.pth", doc)
    return odii.load(f"fasterrcnn-{variant}", weights=path, **kwargs)


def test_names_and_aliases():
    models = {m["name"]: m for m in odii.list_models()}
    for variant, spec in FASTERRCNN_VARIANTS.items():
        meta = models[f"fasterrcnn-{variant}"]
        assert meta["family"] == "fasterrcnn" and meta["input_size"] == spec["size"]
        assert meta["weights_url"].endswith(spec["file"]) and "hub_id" not in meta
        for alias in (spec["builder"], f"faster-rcnn-{variant}"):
            assert odii.registry.resolve(alias).name == f"fasterrcnn-{variant}"
    assert not odii.registry.has("faster-rcnn") and not odii.registry.has("fasterrcnn")


def test_custom_class_count_and_names(tmp_path, states):
    with pytest.warns(UserWarning, match="class_0"):
        det = _load(tmp_path, states["mobilenet"])
    assert det.class_names == ["class_0", "class_1", "class_2"]
    assert det.post.num_classes == 3 and det.post.class_ids == [1, 2, 3]
    names = tmp_path / "names.txt"
    names.write_text("a\nb\nc\n")
    assert _load(tmp_path, states["mobilenet"], class_names=names).class_names == ["a", "b", "c"]
    with pytest.raises(ValueError, match="num_classes=3"):
        _load(tmp_path, states["mobilenet"], class_names=["a"])


def test_coco_head(tmp_path, states):
    doc = _with_rows(states["mobilenet"], 91)
    det = _load(tmp_path, doc)
    assert det.class_names == load_coco_names() and det.post.class_ids == COCO_IDS
    eighty = [f"c{i}" for i in range(80)]
    assert _load(tmp_path, doc, class_names=eighty).post.class_ids == COCO_IDS
    ninety = [f"c{i}" for i in range(90)]
    det = _load(tmp_path, doc, class_names=ninety)
    assert det.post.class_ids == list(range(1, 91)) and det.class_names == ninety
    with pytest.raises(ValueError, match="num_classes=80"):
        _load(tmp_path, doc, class_names=["a"])


def test_eighty_custom_classes_are_assumed_to_be_coco(tmp_path, states):
    det = _load(tmp_path, _with_rows(states["mobilenet"], 81))
    assert det.class_names == load_coco_names() and det.post.class_ids == list(range(1, 81))


@pytest.mark.parametrize("has,asked,message", [
    ("r50", "r50v2", "does fit fasterrcnn-r50\\."),
    ("r50v2", "r50", "does fit fasterrcnn-r50v2"),
    ("mobilenet", "r50", "does fit fasterrcnn-mobilenet\\."),
    ("r50", "mobilenet-320", "does fit fasterrcnn-r50\\."),
])
def test_wrong_variant(tmp_path, states, has, asked, message):
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, states[has], asked)


def test_mobilenet_training_args_decide_the_size(tmp_path, states):
    names = ["a", "b", "c"]
    for variant in ("mobilenet", "mobilenet-320"):
        det = _load(tmp_path, states["mobilenet"], variant, class_names=names)
        assert det.pre.size == FASTERRCNN_VARIANTS[variant]["size"]
    doc = {"model": states["mobilenet"], "args": argparse.Namespace(
        model="fasterrcnn_mobilenet_v3_large_320_fpn")}
    assert _load(tmp_path, doc, "mobilenet-320", class_names=names).pre.size == 320
    with pytest.raises(ValueError, match="does fit fasterrcnn-mobilenet-320"):
        _load(tmp_path, doc, "mobilenet", class_names=names)


def test_custom_anchors_are_refused(tmp_path, states):
    state = dict(states["r50"])
    state["rpn.head.cls_logits.weight"] = torch.zeros(5, 256, 1, 1)
    with pytest.raises(ValueError, match="5 anchors.*Custom anchors"):
        _load(tmp_path, state, "r50")


@pytest.mark.parametrize("extra,name", [
    ("roi_heads.mask_head.0.0.weight", "Mask R-CNN"),
    ("roi_heads.keypoint_head.0.weight", "Keypoint R-CNN"),
    ("head.classification_head.cls_logits.weight", "RetinaNet"),
    ("head.regression_head.bbox_ctrness.weight", "FCOS"),
    ("head.classification_head.module_list.0.weight", "SSD"),
])
def test_other_detectors_are_named(tmp_path, states, extra, name):
    state = {extra: torch.zeros(1)}
    if extra.startswith("roi_heads."):  # these have every Faster R-CNN weight too
        state.update(states["r50"])
    elif name == "FCOS":
        state["head.classification_head.cls_logits.weight"] = torch.zeros(1)
    with pytest.raises(ValueError, match=f"is a {name} model"):
        _load(tmp_path, state, "r50")


def test_other_files_are_refused(tmp_path):
    with pytest.raises(ValueError, match="not a torchvision Faster R-CNN"):
        _load(tmp_path, {"model": {"x": torch.zeros(1)}})
    whole = torch.nn.Linear(1, 1)
    with pytest.raises(ValueError, match=r"model\.state_dict\(\)"):
        _load(tmp_path, {"model": whole}, trust=True)
    with pytest.raises(ValueError, match="trust=True"):
        _load(tmp_path, {"model": whole})


@pytest.mark.parametrize("form", ["bare", "model", "state_dict", "model_state_dict", "module.",
                                  "lightning"])
def test_checkpoint_layouts(tmp_path, states, form):
    state = states["mobilenet"]
    if form == "module.":
        doc = {"model": {f"module.{k}": v for k, v in state.items()}}
    elif form == "lightning":
        doc = {"state_dict": {f"model.{k}": v for k, v in state.items()}}
    else:
        doc = state if form == "bare" else {form: state, "epoch": 3}
    det = _load(tmp_path, doc, class_names=["a", "b", "c"])
    loaded = det.model.module.box_predictor.cls_score.weight
    assert torch.equal(loaded, state["roi_heads.box_predictor.cls_score.weight"])


def test_references_checkpoint_loads_in_safe_mode(tmp_path, states):
    weight = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.SGD([weight], lr=0.1, momentum=0.9)
    doc = {"model": states["mobilenet"], "optimizer": optimizer.state_dict(), "epoch": 1,
           "lr_scheduler": torch.optim.lr_scheduler.MultiStepLR(optimizer, [1]).state_dict(),
           "args": argparse.Namespace(model="fasterrcnn_mobilenet_v3_large_fpn", weights=None,
                                      weights_backbone="IMAGENET1K_V1")}
    assert _load(tmp_path, doc, class_names=["a", "b", "c"]).pre.size == 800


def test_old_torchvision_key_names(tmp_path, states):
    old = {}
    for key, value in states["r50"].items():
        key = key.replace("rpn.head.conv.0.0.", "rpn.head.conv.")
        for block in ("inner_blocks", "layer_blocks"):
            for i in range(4):
                key = key.replace(f"fpn.{block}.{i}.0.", f"fpn.{block}.{i}.")
        old[key] = value
    assert old.keys() != states["r50"].keys()
    _load(tmp_path, old, "r50", class_names=["a", "b", "c"])


def _eps(det):
    return {m.eps for m in det.model.module.backbone.modules()
            if isinstance(m, torch.nn.BatchNorm2d)}


def _references(weights):
    return argparse.Namespace(model="fasterrcnn_resnet50_fpn", weights=weights,
                              weights_backbone="ResNet50_Weights.IMAGENET1K_V1")


@pytest.mark.parametrize("tracked,args,eps", [
    (True, None, 1e-5),  # trained with ordinary batch norm
    (False, None, 0.0),  # the COCO weights, or fine-tuned from them
    (False, argparse.Namespace(lr=0.1), 0.0),
    (False, _references("FasterRCNN_ResNet50_FPN_Weights.COCO_V1"), 0.0),
    (False, _references(None), 1e-5),  # references/detection without --weights
    (False, _references(""), 1e-5),
])
def test_batch_norm_eps(tmp_path, states, tracked, args, eps):
    state = states["r50"]
    if not tracked:
        state = {k: v for k, v in state.items() if not k.endswith("num_batches_tracked")}
    doc = {"model": state} if args is None else {"model": state, "args": args}
    assert _eps(_load(tmp_path, doc, "r50", class_names=["a", "b", "c"])) == {eps}


@pytest.mark.parametrize("variant", ["r50v2", "mobilenet"])
def test_batch_norm_eps_is_only_changed_for_r50(tmp_path, states, variant):
    state = {k: v for k, v in states[variant].items() if not k.endswith("num_batches_tracked")}
    assert _eps(_load(tmp_path, state, variant, class_names=["a", "b", "c"])) == {1e-5}


def test_size_and_fixed_size(tmp_path, states):
    kwargs = {"class_names": ["a", "b", "c"]}
    det = _load(tmp_path, states["mobilenet"], size=400, **kwargs)
    assert (det.pre.size, det.pre.max_size) == (400, 666.5)
    det = _load(tmp_path, states["mobilenet"], fixed_size=False, **kwargs)
    assert det.pre.size == 800
    with pytest.raises(ValueError, match="variable-size"):
        _load(tmp_path, states["mobilenet"], fixed_size=True, **kwargs)


def test_module_imports_and_runs_without_torch():
    code = """
import sys
import numpy as np
from odii.models.fasterrcnn import FasterRCNNPostprocessor, ShortestEdgeResize

x, meta = ShortestEdgeResize(64, 128)(np.zeros((48, 64, 3), np.uint8))
scores, boxes = np.zeros((1, 1, 2), np.float32), np.zeros((1, 1, 2, 4), np.float32)
scores[0, 0, 1], boxes[0, 0, 1] = 0.9, (1, 1, 20, 20)
assert len(FasterRCNNPostprocessor(1)((scores, boxes), meta, 0.5, 0.5)) == 1
sys.exit(int("torch" in sys.modules or "torchvision" in sys.modules))
"""
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


# -- the COCO weights -------------------------------------------------------------------------


def _stock(monkeypatch, weights_dir, variant, **kwargs):
    """torchvision's model with its COCO weights, read from the local file."""
    spec = FASTERRCNN_VARIANTS[variant]
    state = load_checkpoint(weights_dir / spec["file"])  # the r50 file is in the old format
    monkeypatch.setattr(torchvision_api, "load_state_dict_from_url", lambda *a, **k: state)
    weights = torchvision_api.get_model_weights(spec["builder"]).COCO_V1
    return getattr(detection, spec["builder"])(weights=weights, **kwargs).eval()


def _coco_file(weights_dir, variant):
    path = weights_dir / FASTERRCNN_VARIANTS[variant]["file"]
    if not path.is_file():
        pytest.skip(f"{path.name} not in ODII_WEIGHTS_DIR")
    return path


@pytest.mark.weights
@pytest.mark.parametrize("variant", list(FASTERRCNN_VARIANTS))
def test_coco_weights_equal_torchvision(monkeypatch, weights_dir, variant):
    det = odii.load(_coco_file(weights_dir, variant), device="cpu")
    assert det.pre.size == FASTERRCNN_VARIANTS[variant]["size"]
    assert det.class_names == load_coco_names()
    for conf, iou, options in ((0.05, 0.5, {}),
                               (0.01, 0.7, {"box_score_thresh": 0.01, "box_nms_thresh": 0.7})):
        model = _stock(monkeypatch, weights_dir, variant, **options)
        for name in PHOTOS:
            image = cv2.imread(str(IMAGES / name))
            result = det(image, conf=conf, iou=iou)
            assert len(result) > 0
            _assert_same(result, _stock_detections(model, image, COCO_IDS))


@pytest.mark.weights
@pytest.mark.parametrize("variant", list(FASTERRCNN_VARIANTS))
def test_coco_weights_are_identified(weights_dir, variant):
    from odii.models.identify import identify

    info = identify(_coco_file(weights_dir, variant))
    assert (info.model, info.num_classes, info.needs) == (f"fasterrcnn-{variant}", 80, [])
    assert info.input_size == FASTERRCNN_VARIANTS[variant]["size"]
