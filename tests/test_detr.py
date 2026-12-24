import copy
import json
import os
import subprocess
import sys
import warnings
from importlib.resources import files
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

import odii
from odii.models import detr
from odii.models.detr import DetrPostprocessor, DetrPreprocessor
from odii.pipeline import load_coco_names
from odii.stages import PreprocessMeta

RF_NA_IDS = {0, 12, 26, 29, 30, 45, 66, 68, 69, 71, 83}  # RF-DETR's N/A columns (COCO ids)
MODERN_SPELLINGS = {"motorbike": "motorcycle", "aeroplane": "airplane", "sofa": "couch",
                    "pottedplant": "potted plant", "diningtable": "dining table",
                    "tvmonitor": "tv"}


def _meta(h=480, w=640, size=(64, 64)):
    return PreprocessMeta((h, w), size)


def _raw(n=2, q=40, c=10, seed=0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 3, (n, q, c)).astype(np.float32)
    boxes = rng.uniform(0.05, 0.95, (n, q, 4)).astype(np.float32)
    return logits, boxes


def _one(logits, boxes):
    """Batch of one: (logits [1,Q,C], boxes [1,Q,4]) from one image's [Q,C] and [Q,4]."""
    return logits[None], boxes[None]


def _assert_same(a, b):
    np.testing.assert_array_equal(a.class_ids, b.class_ids)
    np.testing.assert_allclose(a.scores, b.scores, rtol=0, atol=1e-6)
    np.testing.assert_allclose(a.xyxy, b.xyxy, rtol=0, atol=1e-3)


# -- preprocessing ------------------------------------------------------------


def test_preprocessor_stretches_to_size_and_reports_meta():
    img = np.zeros((100, 200, 3), np.uint8)
    x, meta = DetrPreprocessor(64, resize="linear")(img)
    assert x.shape == (1, 3, 64, 64) and x.dtype == np.float32
    assert meta.orig_size == (100, 200) and meta.input_size == (64, 64)
    assert meta.ratio == pytest.approx((64 / 200, 64 / 100))


def test_preprocessor_converts_bgr_to_rgb_and_scales_to_unit_range():
    blue = np.zeros((32, 32, 3), np.uint8)
    blue[..., 0] = 255  # BGR blue
    for resize in ("linear", "pil"):
        x, _ = DetrPreprocessor(32, resize=resize)(blue)
        assert x[0, 2].min() == pytest.approx(1.0)
        assert np.abs(x[0, :2]).max() == 0.0


def _slicing_fill(pre, image):
    """The _fill before cvtColor: slice to RGB, copy the frame, then resize and scale."""
    in_h, in_w = pre.size
    rgb = image[:, :, ::-1]
    if pre.resize == "pil":
        resized = Image.fromarray(np.ascontiguousarray(rgb)).resize(
            (in_w, in_h), Image.Resampling.BILINEAR)
        out = np.asarray(resized, dtype=np.float32) / 255.0
    else:
        out = cv2.resize(np.ascontiguousarray(rgb, dtype=np.float32), (in_w, in_h),
                         interpolation=cv2.INTER_LINEAR) / 255.0
    if pre.normalize:
        out = (out - detr._MEAN) / detr._STD
    return out.transpose(2, 0, 1)


def test_bgr_to_rgb_fill_matches_slicing_reference():
    rng = np.random.default_rng(3)
    frame = rng.integers(0, 256, (61, 83, 3), dtype=np.uint8)
    readonly = frame.copy()
    readonly.flags.writeable = False
    strided = rng.integers(0, 256, (122, 166, 3), dtype=np.uint8)[::2, 1::2]
    assert not strided.flags.c_contiguous
    for resize in ("linear", "pil"):
        for normalize in (False, True):
            pre = DetrPreprocessor(40, resize=resize, normalize=normalize)
            for img in (frame, readonly, strided):
                batch, _ = pre.pre_batch([img])
                np.testing.assert_array_equal(batch[0], _slicing_fill(pre, img))


def test_bgr_to_rgb_fill_keeps_slicing_for_other_inputs():
    rng = np.random.default_rng(4)
    deep = rng.integers(0, 65536, (30, 20, 3), dtype=np.uint16)
    pre = DetrPreprocessor(16, resize="linear")
    batch, _ = pre.pre_batch([deep])
    np.testing.assert_array_equal(batch[0], _slicing_fill(pre, deep))
    four = np.zeros((30, 20, 4), np.uint8)
    for resize in ("linear", "pil"):
        with pytest.raises(ValueError):
            DetrPreprocessor(16, resize=resize)(four)


def test_preprocessor_imagenet_normalization():
    gray = np.full((16, 16, 3), 128, np.uint8)
    pre = DetrPreprocessor(16, resize="linear", normalize=True)
    x, _ = pre(gray)
    mean = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
    expected = np.broadcast_to((128 / 255 - mean) / std, (3, 16, 16))
    np.testing.assert_allclose(x[0], expected, rtol=0, atol=1e-6)
    assert pre.output_format == "detr_rgb_imagenet_nchw"
    assert DetrPreprocessor(16).output_format == "detr_rgb01_nchw"


def test_preprocessor_batch_equals_single_and_empty_batch():
    rng = np.random.default_rng(1)
    imgs = [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for h, w in ((50, 80), (90, 40))]
    pre = DetrPreprocessor(32, resize="pil", normalize=False)
    batch, metas = pre.pre_batch(imgs)
    for i, img in enumerate(imgs):
        single, meta = pre(img)
        np.testing.assert_array_equal(batch[i : i + 1], single)
        assert metas[i].orig_size == meta.orig_size
    empty, empty_metas = pre.pre_batch([])
    assert empty.shape == (0, 3, 32, 32) and empty_metas == []


def test_preprocessor_validation_and_tuple_size():
    with pytest.raises(ValueError, match="positive"):
        DetrPreprocessor(0)
    with pytest.raises(ValueError, match="resize"):
        DetrPreprocessor(64, resize="nearest")
    assert DetrPreprocessor((48, 96)).size == (48, 96)


# -- postprocessing -----------------------------------------------------------


def test_torch_and_numpy_paths_agree():
    torch = pytest.importorskip("torch")
    logits, boxes = _raw()
    post = DetrPostprocessor(6, class_ids=[1, 2, 4, 5, 7, 9], max_dets=25)
    metas = [_meta(480, 640), _meta(300, 200)]
    np_out = post.post_batch((logits, boxes), metas, 0.2, 0.5)
    th_out = post.post_batch((torch.from_numpy(logits), torch.from_numpy(boxes)), metas, 0.2, 0.5)
    assert len(np_out) == len(th_out) == 2
    for a, b in zip(np_out, th_out):
        assert len(a) > 0
        _assert_same(a, b)


def test_class_ids_select_columns_and_renumber():
    logits = np.full((1, 3, 5), -10.0, np.float32)
    logits[0, 0, 0] = 10.0  # not a real class: ignored
    logits[0, 1, 3] = 10.0  # real class at column 3 -> output class 1
    boxes = np.full((1, 3, 4), 0.5, np.float32)
    det = DetrPostprocessor(2, class_ids=[1, 3])(_one(logits[0], boxes[0]), _meta(), 0.5, 0.5)
    assert det.class_ids.tolist() == [1]


def test_same_query_can_give_two_classes_and_no_nms():
    logits = np.full((1, 4, 3), -10.0, np.float32)
    logits[0, 2, [0, 1]] = 5.0
    boxes = np.tile(np.array([0.5, 0.5, 0.4, 0.4], np.float32), (1, 4, 1))
    for iou in (0.01, 0.99):
        det = DetrPostprocessor(3)(_one(logits[0], boxes[0]), _meta(), 0.5, iou)
        assert sorted(det.class_ids.tolist()) == [0, 1]
        assert np.allclose(det.xyxy[0], det.xyxy[1])


def test_conf_threshold_is_inclusive():
    logits = np.zeros((1, 1, 1), np.float32)
    boxes = np.array([[[0.5, 0.5, 0.5, 0.5]]], np.float32)
    post = DetrPostprocessor(1)
    assert len(post(_one(logits[0], boxes[0]), _meta(), 0.5, 0.5)) == 1
    logits[0, 0, 0] = -1e-4
    assert len(post(_one(logits[0], boxes[0]), _meta(), 0.5, 0.5)) == 0


def test_empty_results_and_batch_of_zero():
    logits = np.full((2, 5, 4), -30.0, np.float32)
    boxes = np.full((2, 5, 4), 0.5, np.float32)
    post = DetrPostprocessor(4)
    for det in post.post_batch((logits, boxes), [_meta(), _meta()], 0.5, 0.5):
        assert len(det) == 0 and det.xyxy.shape == (0, 4)
    assert post.post_batch((logits[:0], boxes[:0]), [], 0.5, 0.5) == []


def test_boxes_map_to_original_pixels_and_clip():
    logits = np.full((1, 2, 1), 5.0, np.float32)
    boxes = np.array([[[0.5, 0.5, 0.5, 0.5], [0.99, 0.99, 0.5, 0.5]]], np.float32)
    det = DetrPostprocessor(1)((logits, boxes), _meta(h=100, w=200), 0.5, 0.5)
    assert det.xyxy[0].tolist() == pytest.approx([50.0, 25.0, 150.0, 75.0])
    assert det.xyxy[1, 2] == 200.0 and det.xyxy[1, 3] == 100.0
    assert (det.xyxy[:, 0::2] <= 200).all() and (det.xyxy[:, 1::2] <= 100).all()


def test_max_dets_keeps_highest_sorted_descending():
    logits, boxes = _raw(n=1, q=30, c=4, seed=3)
    det = DetrPostprocessor(4, max_dets=7)(_one(logits[0], boxes[0]), _meta(), 0.0, 0.5)
    assert len(det) == 7
    assert np.all(np.diff(det.scores) <= 0)
    assert DetrPostprocessor(4).max_dets == 300


def test_ties_keep_query_major_order_on_both_paths():
    torch = pytest.importorskip("torch")
    logits = np.zeros((1, 2, 3), np.float32)  # every score is 0.5
    boxes = np.full((1, 2, 4), 0.5, np.float32)
    post = DetrPostprocessor(3, max_dets=4)
    for raw in ((logits, boxes), (torch.from_numpy(logits), torch.from_numpy(boxes))):
        det = post.post_batch(raw, [_meta()], 0.1, 0.5)[0]
        assert det.class_ids.tolist() == [0, 1, 2, 0]


def test_nan_scores_are_dropped_without_warnings():
    logits = np.array([[[np.nan, 1.0], [1000.0, -1000.0]]], np.float32)
    boxes = np.full((1, 2, 4), 0.5, np.float32)
    with np.errstate(over="raise", invalid="raise"):
        det = DetrPostprocessor(2)((logits, boxes), _meta(), 0.0, 0.5)
    assert np.isfinite(det.scores).all() and len(det) == 3


def test_float16_input_matches_float32_of_same_values():
    logits, boxes = _raw(n=1, q=20, c=5, seed=4)
    post = DetrPostprocessor(5)
    a = post.post_batch((logits.astype(np.float16), boxes), [_meta()], 0.3, 0.5)[0]
    rounded = logits.astype(np.float16).astype(np.float32)
    b = post.post_batch((rounded, boxes), [_meta()], 0.3, 0.5)[0]
    _assert_same(a, b)


def test_post_batch_equals_single_images():
    logits, boxes = _raw(n=3, q=25, c=6, seed=5)
    post = DetrPostprocessor(6, max_dets=40)
    metas = [_meta(480, 640), _meta(100, 80), _meta(33, 17)]
    batch = post.post_batch((logits, boxes), metas, 0.2, 0.5)
    for i in range(3):
        _assert_same(batch[i], post((logits[i : i + 1], boxes[i : i + 1]), metas[i], 0.2, 0.5))


def test_validation():
    with pytest.raises(ValueError, match="class_ids"):
        DetrPostprocessor(3, class_ids=[0, 1])
    with pytest.raises(ValueError, match="max_dets"):
        DetrPostprocessor(3, max_dets=0)


def test_module_is_torch_free_to_import_and_run():
    code = (
        "import sys, numpy as np\n"
        "from odii.models.detr import DetrPreprocessor, DetrPostprocessor\n"
        "x, m = DetrPreprocessor(32, 'pil', True)(np.zeros((40, 50, 3), np.uint8))\n"
        "raw = (np.zeros((1, 4, 2), np.float32), np.full((1, 4, 4), .5, np.float32))\n"
        "d = DetrPostprocessor(2)(raw, m, 0.4, 0.5)\n"
        "assert x.shape == (1, 3, 32, 32) and len(d) == 8\n"
        "bad = [n for n in ('torch', 'transformers') if n in sys.modules]\n"
        "sys.exit(0 if not bad else print(bad) or 1)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_resolve_and_bad_inputs_raise_clear_errors():
    with pytest.raises(ValueError, match="unknown family"):
        detr.build("yolo", "n", weights="x.pth")
    with pytest.raises(ValueError, match="unknown rfdetr size"):
        detr.build("rfdetr", "xl", weights="x.pth")
    with pytest.raises(FileNotFoundError, match="Weights file not found"):
        odii.load("rfdetr-n", weights="/nonexistent/model.pth")
    with pytest.raises(FileNotFoundError, match="config.json"):
        odii.load("rfdetr-n", weights=Path(__file__).parent)
    with pytest.raises(ValueError, match="Hub ID 'Roboflow/rf-detr-nano'"):
        odii.load("rfdetr-n")
    with pytest.raises(ValueError, match="Hub ID 'ustc-community/dfine-nano-coco'"):
        odii.load("dfine-n")


# -- catalogue and config -----------------------------------------------------


def test_catalogue_entries_and_aliases_without_torch():
    code = (
        "import sys, odii\n"
        "names = {m['name']: m for m in odii.list_models()}\n"
        "assert names['rfdetr-s']['hub_id'] == 'Roboflow/rf-detr-small'\n"
        "assert names['dfine-x']['family'] == 'dfine'\n"
        "from odii.registry import resolve\n"
        "assert resolve('rf-detr-nano').name == 'rfdetr-n'\n"
        "assert resolve('d-fine-n').name == 'dfine-n'\n"
        "assert resolve('dfine-nano').name == 'dfine-n'\n"
        "bad = [n for n in ('torch', 'transformers') if n in sys.modules]\n"
        "sys.exit(0 if not bad else print(bad) or 1)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_bundled_configs_are_packaged_without_labels():
    for name in ("rfdetr-n", "rfdetr-s", "rfdetr-m", "rfdetr-l", "dfine-n", "dfine-s",
                 "dfine-m", "dfine-l", "dfine-x"):
        data = json.loads(files("odii").joinpath(f"data/detr/{name}.json").read_text())
        assert "id2label" not in data and "label2id" not in data
        assert data["model_type"] in ("rf_detr", "d_fine")


def test_load_config_shapes_and_num_labels():
    pytest.importorskip("transformers")
    assert detr.load_config("rfdetr", "n", num_labels=91).num_labels == 91
    assert detr.load_config("dfine", "x").num_labels == 80
    with pytest.raises(ValueError):
        detr.load_config("dfine", "xl")


def test_bundled_configs_build_the_upstream_tensor_counts():
    torch = pytest.importorskip("torch")
    from transformers import AutoModelForObjectDetection

    counts = {"rfdetr-n": 473, "rfdetr-s": 499, "rfdetr-m": 525, "rfdetr-l": 525,
              "dfine-n": 668, "dfine-s": 788, "dfine-m": 1041, "dfine-l": 1245, "dfine-x": 1513}
    for name, expected in counts.items():
        family, variant = name.split("-")
        cfg = detr.load_config(family, variant)
        with torch.device("meta"):
            model = AutoModelForObjectDetection.from_config(cfg)
        assert len(model.state_dict()) == expected, name


def test_transformers_missing_or_old_gives_detr_hint(monkeypatch):
    import importlib.util

    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(transformers, "__version__", "5.19.0")
    with pytest.raises(ImportError, match=r'odii\[detr\]'):
        detr._require_transformers()
    monkeypatch.undo()
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None)
    with pytest.raises(ImportError, match=r'odii\[detr\]'):
        detr._require_transformers()


def test_missing_torch_gives_torch_hint(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "torch", None)
    weights = tmp_path / "model.pth"
    weights.write_text("x")
    with pytest.raises(ImportError, match=r"odii\[torch\]"):
        odii.load("rfdetr-n", weights=weights)


def test_provenance_with_folder_weights(tiny_rf):
    pytest.importorskip("torch")
    det = odii.load("rfdetr-n", weights=str(tiny_rf), size=64, provenance=True)
    assert det.provenance and det.weights_sha256 is None
    assert det.model_name == "rfdetr-n"


# -- tiny models for build() ---------------------------------------------------


def _coco_rf_names():
    names = load_coco_names()
    out, it = {}, iter(names)
    for i in range(91):
        out[i] = "N/A" if i in RF_NA_IDS else next(it)
    return out


def _tiny_rf_dict(size_keys=None, num_labels=91):
    d = json.loads(files("odii").joinpath("data/detr/rfdetr-n.json").read_text())
    d["backbone_config"].update(hidden_size=64, num_attention_heads=2)
    d.update(d_model=64, decoder_ffn_dim=128, decoder_self_attention_heads=4,
             decoder_cross_attention_heads=4, num_labels=num_labels, num_queries=10,
             id2label={str(k): v for k, v in _coco_rf_names().items()})
    if size_keys:
        d["backbone_config"]["image_size"] = size_keys["image_size"]
        d["decoder_layers"] = size_keys["decoder_layers"]
    return d


def _save_hf(config_dict: dict, folder: Path) -> Path:
    import torch
    from transformers import AutoConfig, AutoModelForObjectDetection

    torch.manual_seed(0)
    cfg = AutoConfig.for_model(**config_dict)
    AutoModelForObjectDetection.from_config(cfg).save_pretrained(folder)
    return folder


def _tiny_dfine_dict():
    d = json.loads(files("odii").joinpath("data/detr/dfine-n.json").read_text())
    d["num_queries"] = 10
    names = [MODERN_SPELLINGS.get(n, n) for n in load_coco_names()]
    d["id2label"] = {str(i): n for i, n in enumerate(names)}
    d["num_labels"] = 80
    return d


@pytest.fixture(scope="module")
def tiny_rf(tmp_path_factory):
    pytest.importorskip("transformers")
    return _save_hf(_tiny_rf_dict(), tmp_path_factory.mktemp("rf_tiny"))


@pytest.fixture(scope="module")
def tiny_df(tmp_path_factory):
    pytest.importorskip("transformers")
    return _save_hf(_tiny_dfine_dict(), tmp_path_factory.mktemp("df_tiny"))


def test_rfdetr_folder_maps_91_columns_to_80_classes(tiny_rf):
    pytest.importorskip("torch")
    det = odii.load("rfdetr-n", weights=str(tiny_rf), size=64, device="cpu")
    assert det.class_names == load_coco_names()
    assert det.pre.size == (64, 64) and det.pre.output_format == "detr_rgb_imagenet_nchw"
    assert det.post.class_ids == [i for i in range(91) if i not in RF_NA_IDS]
    raw = (np.zeros((1, 3, 91), np.float32), np.full((1, 3, 4), .5, np.float32))
    raw[0][0, 0, 2] = 10.0  # bicycle, COCO id 2 -> class 1
    raw[0][0, 0, 90] = 10.0  # toothbrush, COCO id 90 -> class 79
    det_out = det.post(raw, _meta(), 0.9, 0.5)
    assert sorted(det_out.class_ids.tolist()) == [1, 79]


def test_dfine_folder_uses_coco_names_for_modern_spellings(tiny_df):
    pytest.importorskip("torch")
    det = odii.load("dfine-n", weights=str(tiny_df), device="cpu")
    assert det.class_names == load_coco_names()
    assert det.pre.size == (640, 640) and det.pre.output_format == "detr_rgb01_nchw"


def test_build_runs_single_and_batched_on_tiny_models(tiny_rf, tiny_df):
    pytest.importorskip("torch")
    rng = np.random.default_rng(2)
    imgs = [rng.integers(0, 256, (s, s + 17, 3), dtype=np.uint8) for s in (60, 90, 120)]
    for det, size in ((odii.load("rfdetr-n", weights=str(tiny_rf), size=64, device="cpu"), 64),
                      (odii.load("dfine-n", weights=str(tiny_df), size=96, device="cpu"), 96)):
        singles = [det(img, conf=0.3) for img in imgs]
        batched = det(imgs, conf=0.3, batch_size=2)
        for a, b in zip(singles, batched):
            np.testing.assert_allclose(a.xyxy, b.xyxy, atol=1e-3)
            np.testing.assert_array_equal(a.class_ids, b.class_ids)
        assert det.pre.size == (size, size)


def test_module_is_deepcopyable_and_exposes_hf(tiny_df):
    pytest.importorskip("torch")
    det = odii.load("dfine-n", weights=str(tiny_df), device="cpu")
    module = det.model.module
    assert module.hf is not None
    twin = copy.deepcopy(module)
    assert type(twin) is detr.DetrModule and twin.hf is not module.hf


def test_wrong_family_and_wrong_size_are_clear_errors(tiny_rf, tiny_df, tmp_path):
    pytest.importorskip("transformers")
    with pytest.raises(ValueError, match="D-FINE.*RF-DETR|RF-DETR.*D-FINE"):
        odii.load("rfdetr-n", weights=str(tiny_df))
    with pytest.raises(ValueError, match="rfdetr-s"):
        odii.load("rfdetr-n", weights=str(_save_hf(
            _tiny_rf_dict({"image_size": 512, "decoder_layers": 3}), tmp_path / "s")))


def test_size_must_match_backbone_or_dfine_stride(tiny_rf, tiny_df):
    pytest.importorskip("torch")
    for name, weights, asked, used in (("rfdetr-n", tiny_rf, 50, 64),
                                       ("dfine-n", tiny_df, 100, 128)):
        with pytest.warns(UserWarning, match="multiple of 32"):
            det = odii.load(name, weights=str(weights), size=asked, device="cpu")
        assert det.pre.size == (used, used)
        det(np.zeros((40, 60, 3), np.uint8))
    with pytest.warns(UserWarning, match="too small"):
        det = odii.load("rfdetr-n", weights=str(tiny_rf), size=32, device="cpu")
    assert det.pre.size == (64, 64)


def test_class_names_length_and_generic_labels(tiny_rf, tmp_path):
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="80 classes"):
        odii.load("rfdetr-n", weights=str(tiny_rf), size=64, device="cpu",
                  class_names=["a", "b"])
    names = tmp_path / "names.txt"
    names.write_text("\n".join(f"c{i}" for i in range(80)) + "\n")
    det = odii.load("rfdetr-n", weights=str(tiny_rf), size=64, device="cpu", class_names=names)
    assert det.class_names[0] == "c0"
    generic = _tiny_rf_dict()
    generic["id2label"] = {str(i): (f"LABEL_{i}" if i not in RF_NA_IDS else "N/A")
                           for i in range(91)}
    folder = _save_hf(generic, tmp_path / "generic")
    with pytest.warns(UserWarning, match="class_0"):
        det = odii.load("rfdetr-n", weights=str(folder), size=64, device="cpu")
    assert det.class_names[:2] == ["class_0", "class_1"] and len(det.class_names) == 80


def test_cli_predict_accepts_folder_weights(tiny_df, tmp_path, capsys):
    pytest.importorskip("torch")
    from odii.cli import main

    img = tmp_path / "img.png"
    import cv2

    cv2.imwrite(str(img), np.full((80, 60, 3), 128, np.uint8))
    code = main(["predict", "dfine-n", str(img), "--weights", str(tiny_df), "--device", "cpu",
                 "--conf", "0.99"])
    assert code == 0
    assert "detections" in capsys.readouterr().err


# -- real weights (set ODII_DETR_DIR to a folder with HF snapshots) -------------

_DETR_DIR = os.environ.get("ODII_DETR_DIR")
real = pytest.mark.skipif(not _DETR_DIR, reason="ODII_DETR_DIR not set")


def _snapshot(name: str) -> Path:
    path = Path(_DETR_DIR) / name
    if not (path / "config.json").is_file():
        pytest.skip(f"{path} is not a Hugging Face model folder")
    return path


@pytest.mark.weights
@real
def test_real_rfdetr_preprocessing_matches_transformers():
    pytest.importorskip("torch")
    from transformers import RfDetrImageProcessor

    folder = _snapshot("rf-detr-nano")
    proc = RfDetrImageProcessor(size={"height": 384, "width": 384})
    img = np.random.default_rng(7).integers(0, 256, (300, 420, 3), dtype=np.uint8)
    ref = proc(images=img[:, :, ::-1].copy(), return_tensors="np")["pixel_values"][0]
    mine = DetrPreprocessor(384, resize="linear", normalize=True)(img)[0][0]
    assert np.abs(ref - mine).mean() < 1e-4
    assert folder.is_dir()


@pytest.mark.weights
@real
def test_real_dfine_preprocessing_matches_official_processor():
    pytest.importorskip("torch")
    from PIL import Image
    from transformers import RTDetrImageProcessor

    _snapshot("dfine-nano-coco")
    proc = RTDetrImageProcessor(size={"height": 640, "width": 640}, use_fast=False)
    img = np.random.default_rng(8).integers(0, 256, (300, 420, 3), dtype=np.uint8)
    rgb = Image.fromarray(img[:, :, ::-1].copy())
    ref = proc(images=rgb, return_tensors="np")["pixel_values"][0]
    mine = DetrPreprocessor(640, resize="pil", normalize=False)(img)[0][0]
    assert np.abs(ref - mine).max() < 1e-6


@pytest.mark.weights
@real
def test_real_rfdetr_and_dfine_load_from_folders_and_detect():
    pytest.importorskip("torch")
    img = np.full((360, 480, 3), 127, np.uint8)
    for name, folder in (("rfdetr-n", "rf-detr-nano"), ("dfine-n", "dfine-nano-coco")):
        det = odii.load(name, weights=str(_snapshot(folder)), device="cpu")
        assert det.class_names == load_coco_names()
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            det(img, conf=0.99)


def test_folder_with_missing_layers_is_refused(tiny_rf, tmp_path):
    from safetensors.torch import load_file, save_file

    for f in tiny_rf.iterdir():
        if f.suffix == ".json":
            (tmp_path / f.name).write_bytes(f.read_bytes())
    state = load_file(tiny_rf / "model.safetensors")
    del state["class_embed.weight"]
    save_file(state, tmp_path / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(ValueError, match="missing 1 tensor"):
        odii.load("rfdetr-n", weights=str(tmp_path), size=64)


def test_folder_trained_at_another_resolution_loads(tmp_path):
    pytest.importorskip("transformers")
    folder = _save_hf(_tiny_rf_dict({"image_size": 128, "decoder_layers": 2}), tmp_path)
    assert odii.load("rfdetr-n", weights=str(folder), size=64, device="cpu").pre.size == (64, 64)


def test_tta_scales_respect_the_smallest_input(tiny_rf):
    det = odii.load("rfdetr-n", weights=str(tiny_rf), size=128, device="cpu")
    assert det.pre.min_size == 64
    image = np.zeros((90, 120, 3), np.uint8)
    odii.tta(det, scales=(1.0, 0.5))(image)
    with pytest.raises(ValueError, match="needs at least 64"):
        odii.tta(det, scales=(1.0, 0.25))(image)


def test_names_from_an_original_checkpoint_are_kept(tiny_df, tmp_path, monkeypatch):
    from transformers import AutoModelForObjectDetection

    from odii.models import _detr_checkpoints as ck

    model = AutoModelForObjectDetection.from_pretrained(tiny_df)
    model.config.id2label = {i: f"LABEL_{i}" for i in range(80)}
    monkeypatch.setattr(ck, "load_original",
                        lambda *a, **k: ck.OriginalCheckpoint(model, load_coco_names(), None, None))
    path = tmp_path / "d.pth"
    path.write_bytes(b"x")
    det = odii.load("dfine-n", weights=str(path), size=128, device="cpu")
    assert det.class_names == load_coco_names()
