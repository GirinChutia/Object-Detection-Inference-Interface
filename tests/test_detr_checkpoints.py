"""Original RF-DETR and D-FINE checkpoints load strictly into transformers models (no network)."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

import torch
from transformers import DFineConfig, RfDetrConfig
from transformers.models.hgnet_v2 import HGNetV2Config
from transformers.utils import logging as hf_logging

from odii.models import _detr_checkpoints as D
from odii.pipeline import load_coco_names

COCO = load_coco_names()
DEPTH = {"n": 2, "s": 3, "m": 2, "l": 2, "x": 2}


def _tiny_config(family, variant, rows):
    """A tiny architecture; the sizes differ only in decoder depth, which is what tests check."""
    if family == "dfine":
        backbone = HGNetV2Config(
            stem_channels=[3, 8, 8], stage_in_channels=[8, 16, 32, 64],
            stage_mid_channels=[8, 8, 16, 32], stage_out_channels=[16, 32, 64, 128],
            stage_num_blocks=[1, 1, 1, 1], stage_downsample=[False, True, True, True],
            stage_light_block=[False, False, True, True], stage_kernel_size=[3, 3, 5, 5],
            stage_numb_of_layers=[2, 2, 2, 2], hidden_sizes=[16, 32, 64, 128],
            use_learnable_affine_block=True, out_indices=[3, 4],
        )
        return DFineConfig(
            backbone_config=backbone, d_model=32, encoder_hidden_dim=32,
            encoder_in_channels=[64, 128], num_feature_levels=2, encoder_ffn_dim=64,
            decoder_ffn_dim=64, decoder_layers=DEPTH[variant], decoder_in_channels=[32, 32],
            encode_proj_layers=[1], feat_strides=[16, 32], decoder_n_points=[2, 2],
            hidden_expansion=0.5, num_queries=10, num_denoising=4, num_labels=rows,
        )
    return RfDetrConfig(
        backbone_config={
            "model_type": "rf_detr_dinov2", "image_size": 32, "patch_size": 16,
            "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2,
            "mlp_ratio": 2, "num_windows": 1, "out_features": ["stage1", "stage2"],
            "window_block_indexes": [0], "use_mask_token": True,
        },
        d_model=32, num_queries=4, group_detr=2, decoder_layers=DEPTH[variant],
        decoder_self_attention_heads=2, decoder_cross_attention_heads=2, decoder_ffn_dim=64,
        intermediate_size=64, decoder_n_points=2, num_feature_levels=1,
        projector_scale_factors=[1.0], num_labels=rows,
    )


@pytest.fixture(autouse=True)
def tiny(request, monkeypatch):
    """Tiny architectures, and only two sizes so the wrong-size search stays fast."""
    if request.node.get_closest_marker("weights"):
        return
    monkeypatch.setattr(D, "_config", _tiny_config)
    monkeypatch.setattr(D, "VARIANTS", {"rfdetr": ("n", "s"), "dfine": ("n", "s")})


def _model(family, variant="n", rows=3, seed=0):
    from transformers import DFineForObjectDetection, RfDetrForObjectDetection

    torch.manual_seed(seed)
    cls = DFineForObjectDetection if family == "dfine" else RfDetrForObjectDetection
    return cls(_tiny_config(family, variant, rows)).eval()


# Hub-style D-FINE names (what save_pretrained writes) back to the original repository's names.
_INVERSE_DFINE = [
    (r"model\.backbone\.model\.embedder\.(stem\w+)\.convolution\.weight", r"backbone.stem.\1.conv.weight"),
    (r"model\.backbone\.model\.embedder\.(stem\w+)\.normalization\.(\w+)", r"backbone.stem.\1.bn.\2"),
    (r"model\.backbone\.model\.embedder\.(.+)", r"backbone.stem.\1"),
    (r"model\.backbone\.model\.encoder\.stages\.(.+)\.convolution\.weight",
     r"backbone.stages.\1.conv.weight"),
    (r"model\.backbone\.model\.encoder\.stages\.(.+)\.normalization\.(\w+)", r"backbone.stages.\1.bn.\2"),
    (r"model\.backbone\.model\.encoder\.stages\.(.+)", r"backbone.stages.\1"),
    (r"model\.encoder\.encoder\.(\d+)\.layers\.0\.fc1\.(\w+)", r"encoder.encoder.\1.layers.0.linear1.\2"),
    (r"model\.encoder\.encoder\.(\d+)\.layers\.0\.fc2\.(\w+)", r"encoder.encoder.\1.layers.0.linear2.\2"),
    (r"model\.encoder\.encoder\.(\d+)\.layers\.0\.self_attn_layer_norm\.(\w+)",
     r"encoder.encoder.\1.layers.0.norm1.\2"),
    (r"model\.encoder\.encoder\.(\d+)\.layers\.0\.final_layer_norm\.(\w+)",
     r"encoder.encoder.\1.layers.0.norm2.\2"),
    (r"model\.encoder\.encoder\.(.+)", r"encoder.encoder.\1"),
    (r"model\.encoder_input_proj\.(\d+)\.0\.weight", r"encoder.input_proj.\1.conv.weight"),
    (r"model\.encoder_input_proj\.(\d+)\.1\.(\w+)", r"encoder.input_proj.\1.norm.\2"),
    (r"model\.encoder\.downsample_convs\.(\d+)\.conv(\d)\.(.+)", r"encoder.downsample_convs.\1.0.cv\2.\3"),
    (r"model\.encoder\.(fpn|pan)_blocks\.(\d+)\.conv1\.(.+)", r"encoder.\1_blocks.\2.cv1.\3"),
    (r"model\.encoder\.(fpn|pan)_blocks\.(\d+)\.csp_rep1\.(.+)", r"encoder.\1_blocks.\2.cv2.0.\3"),
    (r"model\.encoder\.(fpn|pan)_blocks\.(\d+)\.conv2\.(.+)", r"encoder.\1_blocks.\2.cv2.1.\3"),
    (r"model\.encoder\.(fpn|pan)_blocks\.(\d+)\.csp_rep2\.(.+)", r"encoder.\1_blocks.\2.cv3.0.\3"),
    (r"model\.encoder\.(fpn|pan)_blocks\.(\d+)\.conv3\.(.+)", r"encoder.\1_blocks.\2.cv3.1.\3"),
    (r"model\.encoder\.(fpn|pan)_blocks\.(\d+)\.conv4\.(.+)", r"encoder.\1_blocks.\2.cv4.\3"),
    (r"model\.encoder\.(.+)", r"encoder.\1"),
    (r"model\.decoder\.(up|reg_scale)", r"decoder.\1"),
    (r"model\.decoder\.layers\.(\d+)\.encoder_attn\.(sampling_offsets|attention_weights|value_proj|output_proj)\.(\w+)",
     r"decoder.decoder.layers.\1.cross_attn.\2.\3"),
    (r"model\.decoder\.layers\.(\d+)\.encoder_attn\.num_points_scale",
     r"decoder.decoder.layers.\1.cross_attn.num_points_scale"),
    (r"model\.decoder\.layers\.(\d+)\.self_attn_layer_norm\.(\w+)", r"decoder.decoder.layers.\1.norm1.\2"),
    (r"model\.decoder\.layers\.(\d+)\.encoder_attn_layer_norm\.(\w+)", r"decoder.decoder.layers.\1.norm2.\2"),
    (r"model\.decoder\.layers\.(\d+)\.final_layer_norm\.(\w+)", r"decoder.decoder.layers.\1.norm3.\2"),
    (r"model\.decoder\.layers\.(\d+)\.fc1\.(\w+)", r"decoder.decoder.layers.\1.linear1.\2"),
    (r"model\.decoder\.layers\.(\d+)\.fc2\.(\w+)", r"decoder.decoder.layers.\1.linear2.\2"),
    (r"model\.decoder\.layers\.(.+)", r"decoder.decoder.layers.\1"),
    (r"model\.decoder\.lqe_layers\.(.+)", r"decoder.decoder.lqe_layers.\1"),
    (r"model\.decoder\.class_embed\.(.+)", r"decoder.dec_score_head.\1"),
    (r"model\.decoder\.bbox_embed\.(.+)", r"decoder.dec_bbox_head.\1"),
    (r"model\.decoder\.pre_bbox_head\.(.+)", r"decoder.pre_bbox_head.\1"),
    (r"model\.decoder_input_proj\.(\d+)\.0\.weight", r"decoder.input_proj.\1.conv.weight"),
    (r"model\.decoder_input_proj\.(\d+)\.1\.(\w+)", r"decoder.input_proj.\1.norm.\2"),
    (r"model\.denoising_class_embed\.(.+)", r"decoder.denoising_class_embed.\1"),
    (r"model\.decoder\.query_pos_head\.(.+)", r"decoder.query_pos_head.\1"),
    (r"model\.enc_output\.0\.(.+)", r"decoder.enc_output.proj.\1"),
    (r"model\.enc_output\.1\.(.+)", r"decoder.enc_output.norm.\1"),
    (r"model\.enc_score_head\.(.+)", r"decoder.enc_score_head.\1"),
    (r"model\.enc_bbox_head\.(.+)", r"decoder.enc_bbox_head.\1"),
]


def _original_dfine(model):
    """Write a model in the D-FINE repository's layout, with combined attention and training keys."""
    import tempfile

    from safetensors.torch import load_file

    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp)
        hub = load_file(Path(tmp, "model.safetensors"))
    out = {}
    for key, value in hub.items():
        for pattern, repl in _INVERSE_DFINE:
            m = re.fullmatch(pattern, key)
            if m:
                out[m.expand(repl)] = value
                break
        else:
            raise AssertionError(f"no inverse rule for {key}")
    for key in [k for k in out if ".self_attn.q_proj." in k]:
        prefix, part = key.split(".self_attn.q_proj.")
        q, k_, v = (out.pop(f"{prefix}.self_attn.{n}_proj.{part}") for n in ("q", "k", "v"))
        out[f"{prefix}.self_attn.in_proj_{part}"] = torch.cat([q, k_, v], dim=0)
    # Keys the loader must drop, as the repository's files carry them.
    out["decoder.anchors"] = torch.zeros(1, 4, 4)
    out["decoder.valid_mask"] = torch.ones(1, 4, 1)
    out["decoder.decoder.up"] = out["decoder.up"].clone()
    out["decoder.decoder.reg_scale"] = out["decoder.reg_scale"].clone()
    out["encoder.input_proj.0.norm.num_batches_tracked"] = torch.tensor(7)
    return out


def _save(obj, path):
    torch.save(obj, path)
    return path


def _assert_same(loaded, expected):
    got, want = loaded.state_dict(), expected.state_dict()
    assert set(got) == set(want)
    for key in want:
        assert torch.equal(got[key], want[key]), key


# D-FINE ------------------------------------------------------------------------------


def test_dfine_round_trip_is_exact(tmp_path):
    model = _model("dfine", "n", rows=3, seed=1)
    path = _save({"model": _original_dfine(model)}, tmp_path / "dfine.pth")
    loaded = D.load_original(path, "dfine", "n")
    _assert_same(loaded.model, model)
    assert not loaded.model.training
    assert loaded.class_ids is None and loaded.input_size is None


def test_ema_weights_are_preferred(tmp_path):
    ema, plain = _model("dfine", "n", rows=3, seed=2), _model("dfine", "n", rows=3, seed=3)
    ckpt = {"ema": {"module": _original_dfine(ema)}, "model": _original_dfine(plain)}
    loaded = D.load_original(_save(ckpt, tmp_path / "ema.pth"), "dfine", "n")
    _assert_same(loaded.model, ema)


def test_module_prefix_and_bare_state_dict(tmp_path):
    model = _model("dfine", "n", rows=3, seed=4)
    original = _original_dfine(model)
    prefixed = {f"module.{k}": v for k, v in original.items()}
    loaded = D.load_original(_save({"model": prefixed}, tmp_path / "m.pth"), "dfine", "n")
    _assert_same(loaded.model, model)
    loaded = D.load_original(_save(original, tmp_path / "bare.pth"), "dfine", "n")
    _assert_same(loaded.model, model)


def test_dfine_custom_class_count_has_no_names(tmp_path):
    model = _model("dfine", "n", rows=3, seed=5)
    loaded = D.load_original(_save({"model": _original_dfine(model)}, tmp_path / "c.pth"), "dfine", "n")
    assert loaded.model.config.num_labels == 3
    assert loaded.class_names is None and loaded.class_ids is None


def test_dfine_80_columns_are_coco(tmp_path):
    model = _model("dfine", "n", rows=80, seed=6)
    loaded = D.load_original(_save({"model": _original_dfine(model)}, tmp_path / "coco.pth"), "dfine", "n")
    assert loaded.class_names == COCO
    assert loaded.class_ids is None


def test_dfine_wrong_size_names_the_right_one(tmp_path):
    model = _model("dfine", "s", rows=3, seed=7)
    path = _save({"model": _original_dfine(model)}, tmp_path / "s.pth")
    with pytest.raises(ValueError, match="Load it with the name dfine-s"):
        D.load_original(path, "dfine", "n")


def test_missing_tensor_is_an_error(tmp_path):
    original = _original_dfine(_model("dfine", "n", rows=3, seed=8))
    del original["encoder.encoder.0.layers.0.linear1.weight"]
    with pytest.raises(ValueError, match="missing"):
        D.load_original(_save({"model": original}, tmp_path / "gap.pth"), "dfine", "n")


def test_unknown_tensor_is_an_error(tmp_path):
    original = _original_dfine(_model("dfine", "n", rows=3, seed=9))
    original["decoder.surprise"] = torch.zeros(2)
    with pytest.raises(ValueError, match="unexpected"):
        D.load_original(_save({"model": original}, tmp_path / "extra.pth"), "dfine", "n")


def test_rfdetr_file_is_not_dfine(tmp_path):
    sd = _rf_sd(_model("rfdetr", rows=3, seed=10))
    with pytest.raises(ValueError, match="looks like an RF-DETR checkpoint"):
        D.load_original(_save({"model": sd}, tmp_path / "rf.pth"), "dfine", "n")


# RF-DETR -------------------------------------------------------------------------------


def _rfdetr_file(tmp_path, name, rows, args=None, seed=0):
    model = _model("rfdetr", "n", rows=rows, seed=seed)
    obj = {"model": _rf_sd(model)}
    if args is not None:
        obj["args"] = args
    return model, _save(obj, tmp_path / name)


def test_rfdetr_round_trip_and_resolution(tmp_path):
    args = argparse.Namespace(num_classes=2, resolution=32, class_names=None)
    model, path = _rfdetr_file(tmp_path, "rf.pth", rows=4, args=args, seed=11)
    loaded = D.load_original(path, "rfdetr", "n")
    _assert_same(loaded.model, model)
    assert loaded.input_size == 32
    assert loaded.class_ids == [0, 1, 2]
    assert loaded.class_names is None


def test_rfdetr_empty_keypoint_mask_is_ignored(tmp_path):
    """Newer rfdetr releases save an empty `_kp_active_mask` with detection models."""
    _, path = _rfdetr_file(tmp_path, "newer.pth", rows=4)
    ckpt = torch.load(path, weights_only=True)
    ckpt["model"]["_kp_active_mask"] = torch.zeros((0, 0), dtype=torch.bool)
    _save(ckpt, path)
    assert D.load_original(path, "rfdetr", "n").model is not None

    ckpt["model"]["_kp_active_mask"] = torch.ones((1, 17), dtype=torch.bool)
    _save(ckpt, path)
    with pytest.raises(ValueError, match="unexpected"):
        D.load_original(path, "rfdetr", "n")


def test_rfdetr_coco_91_columns_map_to_80_classes(tmp_path):
    _, path = _rfdetr_file(tmp_path, "coco.pth", rows=91, args=argparse.Namespace(num_classes=2))
    loaded = D.load_original(path, "rfdetr", "n")
    assert loaded.class_names == COCO
    assert len(loaded.class_ids) == 80
    assert loaded.class_ids[0] == 1 and loaded.class_ids[-1] == 90
    assert 0 not in loaded.class_ids and 12 not in loaded.class_ids and 83 not in loaded.class_ids
    assert loaded.model.class_embed.weight.shape[0] == 91


def test_rfdetr_custom_names_are_not_coco(tmp_path):
    names = [f"thing{i}" for i in range(90)]
    _, path = _rfdetr_file(tmp_path, "dense.pth", rows=91, args=argparse.Namespace(class_names=names))
    loaded = D.load_original(path, "rfdetr", "n")
    assert loaded.class_names == names
    assert loaded.class_ids == list(range(90))


def test_rfdetr_custom_names_with_three_classes(tmp_path):
    args = argparse.Namespace(num_classes=2, class_names=["cat", "dog", "bird"], resolution=32)
    _, path = _rfdetr_file(tmp_path, "named.pth", rows=4, args=args)
    loaded = D.load_original(path, "rfdetr", "n")
    assert loaded.class_names == ["cat", "dog", "bird"]
    assert loaded.class_ids == [0, 1, 2]


@pytest.mark.parametrize(
    ("names", "expected"),
    [(["cat", "dog"], ["cat", "dog", "class_2"]), (["a", "b", "c", "d", "e"], None)],
)
def test_rfdetr_names_of_wrong_length(tmp_path, names, expected):
    args = argparse.Namespace(class_names=names)
    _, path = _rfdetr_file(tmp_path, "names.pth", rows=4, args=args)
    loaded = D.load_original(path, "rfdetr", "n")
    assert loaded.class_names == expected
    assert loaded.class_ids == [0, 1, 2]


def test_rfdetr_lightning_checkpoint(tmp_path):
    model = _model("rfdetr", rows=4, seed=12)
    state = {f"model._orig_mod.{k}": v for k, v in _rf_sd(model).items()}
    state["criterion.weight"] = torch.zeros(1)
    path = _save(
        {"state_dict": state, "hyper_parameters": {"resolution": 32, "class_names": ["a", "b", "c"]}},
        tmp_path / "lightning.ckpt",
    )
    loaded = D.load_original(path, "rfdetr", "n")
    _assert_same(loaded.model, model)
    assert loaded.class_names == ["a", "b", "c"] and loaded.input_size == 32


def _rf_sd(model):
    import tempfile

    from safetensors.torch import load_file

    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp)
        return load_file(Path(tmp, "model.safetensors"))


def test_segmentation_checkpoint_is_refused(tmp_path):
    sd = _rf_sd(_model("rfdetr", rows=4, seed=13))
    sd["segmentation_head.spatial_features_proj.weight"] = torch.zeros(4, 4)
    with pytest.raises(ValueError, match="segmentation or keypoint"):
        D.load_original(_save({"model": sd}, tmp_path / "seg.pth"), "rfdetr", "n")


def test_dfine_file_is_not_rfdetr(tmp_path):
    original = _original_dfine(_model("dfine", "n", rows=3, seed=14))
    with pytest.raises(ValueError, match="looks like a D-FINE checkpoint"):
        D.load_original(_save({"model": original}, tmp_path / "df.pth"), "rfdetr", "n")


def test_rfdetr_wrong_size_names_the_right_one(tmp_path):
    _, path = _rfdetr_file(tmp_path, "rf3.pth", rows=4, seed=15)
    # Built with decoder depth 2 ("n"); loading as "s" (depth 3) must point at "n".
    with pytest.raises(ValueError, match="Load it with the name rfdetr-n"):
        D.load_original(path, "rfdetr", "s")


# Safe loading ------------------------------------------------------------------------


class _Evil:
    """Pickles as a call to open(marker, "w"), so loading it creates the marker file."""

    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return (open, (self.marker, "w"))


@pytest.mark.parametrize("family", ["rfdetr", "dfine"])
def test_pickled_objects_are_refused_without_trust(tmp_path, family):
    marker = tmp_path / "marker.txt"
    if family == "rfdetr":
        sd = _rf_sd(_model("rfdetr", rows=4))
    else:
        sd = _original_dfine(_model("dfine", rows=3))
    path = _save({"model": sd, "args": _Evil(marker)}, tmp_path / "evil.pth")
    with pytest.raises(ValueError, match="trust=True"):
        D.load_original(path, family, "n")
    assert not marker.exists()


def test_namespace_loads_but_other_classes_do_not(tmp_path):
    sd = _rf_sd(_model("rfdetr", rows=4))
    ok = _save({"model": sd, "args": argparse.Namespace(resolution=32)}, tmp_path / "ns.pth")
    assert D.load_original(ok, "rfdetr", "n").input_size == 32
    marker = tmp_path / "marker.txt"
    bad = _save({"model": sd, "args": _Evil(marker)}, tmp_path / "bad.pth")
    with pytest.raises(ValueError, match="trust=True"):
        D.load_original(bad, "rfdetr", "n")
    assert not marker.exists()


def test_trust_allows_pickled_objects(tmp_path):
    marker = tmp_path / "marker.txt"
    sd = _rf_sd(_model("rfdetr", rows=4))
    path = _save({"model": sd, "args": _Evil(marker)}, tmp_path / "trust.pth")
    D.load_original(path, "rfdetr", "n", trust=True)
    assert marker.exists()


def test_bad_family_or_size_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="family"):
        D.load_original(tmp_path / "x.pth", "yolo", "n")
    with pytest.raises(ValueError, match="sizes are"):
        D.load_original(tmp_path / "x.pth", "dfine", "q")


def test_transformers_logging_is_restored(tmp_path):
    original = _original_dfine(_model("dfine", "n", rows=3, seed=16))
    path = _save({"model": original}, tmp_path / "log.pth")
    hf_logging.set_verbosity_info()
    try:
        D.load_original(path, "dfine", "n")
        assert hf_logging.get_verbosity() == hf_logging.logging.INFO
        assert hf_logging.is_progress_bar_enabled()
    finally:
        hf_logging.set_verbosity_warning()


# Real files ----------------------------------------------------------------------------


def _real_dir():
    d = os.environ.get("ODII_DETR_PTH_DIR")
    if not d or not Path(d).is_dir():
        pytest.skip("ODII_DETR_PTH_DIR not set")
    return Path(d)


@pytest.mark.weights
def test_real_files_load_strictly():
    pth = _real_dir()
    loaded = D.load_original(pth / "dfine_n_coco.pth", "dfine", "n")
    assert loaded.class_names == COCO and loaded.class_ids is None
    loaded = D.load_original(pth / "rfdetr_nano.pth", "rfdetr", "n")
    assert loaded.class_names == COCO and len(loaded.class_ids) == 80
    assert loaded.input_size == 384
    with pytest.raises(ValueError, match="dfine-s"):
        D.load_original(pth / "dfine_s_coco.pth", "dfine", "n")


@pytest.mark.weights
def test_real_dfine_nano_matches_hub_snapshot():
    pytest.importorskip("transformers")
    from transformers import DFineForObjectDetection

    try:
        hub = DFineForObjectDetection.from_pretrained("ustc-community/dfine-nano-coco", local_files_only=True)
    except OSError:
        pytest.skip("ustc-community/dfine-nano-coco is not in the local Hub cache")
    loaded = D.load_original(_real_dir() / "dfine_n_coco.pth", "dfine", "n")
    _assert_same(loaded.model, hub)


def _resized(path, out, side):
    """The same file with its position embedding laid out for another resolution."""
    ckpt = torch.load(path, weights_only=False)
    key = "backbone.0.encoder.encoder.embeddings.position_embeddings"
    table = ckpt["model"][key]
    ckpt["model"][key] = torch.randn(1, side * side + 1, table.shape[-1])
    return _save(ckpt, out)


def test_rfdetr_trained_at_another_resolution(tmp_path):
    _, path = _rfdetr_file(tmp_path, "rf.pth", rows=4)
    loaded = D.load_original(_resized(path, tmp_path / "big.pth", side=3), "rfdetr", "n")
    assert loaded.input_size == 48  # 3 patches of 16, read from the embedding
    assert loaded.model.config.backbone_config.image_size == 48
