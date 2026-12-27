"""Load the authors' own RF-DETR and D-FINE checkpoints into transformers models.

RF-DETR files come from the `rfdetr` package, D-FINE files from the Peterande/D-FINE repository.
Tensors are renamed to the layout transformers loads, and the load is strict: a missing,
unexpected or mismatched tensor raises, so a model never keeps random layers.
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from typing import Any

from ..pipeline import load_coco_names
from ..weights import check_weights_path, load_checkpoint

VARIANTS = {"rfdetr": ("n", "s", "m", "l"), "dfine": ("n", "s", "m", "l", "x")}
_TITLE = {"rfdetr": "RF-DETR", "dfine": "D-FINE"}
_NAMED = {"rfdetr": "an RF-DETR", "dfine": "a D-FINE"}
CLASS_HEADS = {"rfdetr": "RfDetrForObjectDetection", "dfine": "DFineForObjectDetection"}
# Category ids of the 80 COCO classes in RF-DETR's 91-column head (0 and the gaps are unused).
COCO_IDS = [i for i in range(1, 91) if i not in {12, 26, 29, 30, 45, 66, 68, 69, 71, 83}]
_OWN_PREFIXES = {
    "rfdetr": ("backbone.0.", "transformer.", "query_feat.", "refpoint_embed."),
    "dfine": ("backbone.stem.", "encoder.input_proj.", "decoder.dec_score_head.", "decoder.decoder."),
}
# Derived buffers and duplicates of decoder.up and decoder.reg_scale are not loaded.
_DROPPED = re.compile(r"decoder\.(anchors|valid_mask|decoder\.(up|reg_scale))|.*num_batches_tracked")

# D-FINE names (original repository) to the names transformers' D-FINE model loads.
# The first rule that fully matches a key wins. Keys no rule matches keep their name,
# so the load reports them as unexpected.
_DFINE_RULE_TEXT = [
    (r"backbone\.stem\.(stem\w+)\.conv\.weight", r"model.backbone.model.embedder.\1.convolution.weight"),
    (r"backbone\.stem\.(stem\w+)\.bn\.(\w+)", r"model.backbone.model.embedder.\1.normalization.\2"),
    (r"backbone\.stem\.(.+)", r"model.backbone.model.embedder.\1"),
    (r"backbone\.stages\.(.+)\.conv\.weight", r"model.backbone.model.encoder.stages.\1.convolution.weight"),
    (r"backbone\.stages\.(.+)\.bn\.(\w+)", r"model.backbone.model.encoder.stages.\1.normalization.\2"),
    (r"backbone\.stages\.(.+)", r"model.backbone.model.encoder.stages.\1"),
    (r"encoder\.encoder\.(\d+)\.layers\.0\.linear1\.(\w+)", r"model.encoder.encoder.\1.layers.0.fc1.\2"),
    (r"encoder\.encoder\.(\d+)\.layers\.0\.linear2\.(\w+)", r"model.encoder.encoder.\1.layers.0.fc2.\2"),
    (r"encoder\.encoder\.(\d+)\.layers\.0\.norm1\.(\w+)",
     r"model.encoder.encoder.\1.layers.0.self_attn_layer_norm.\2"),
    (r"encoder\.encoder\.(\d+)\.layers\.0\.norm2\.(\w+)",
     r"model.encoder.encoder.\1.layers.0.final_layer_norm.\2"),
    (r"encoder\.encoder\.(.+)", r"model.encoder.encoder.\1"),
    (r"encoder\.input_proj\.(\d+)\.conv\.weight", r"model.encoder_input_proj.\1.0.weight"),
    (r"encoder\.input_proj\.(\d+)\.norm\.(\w+)", r"model.encoder_input_proj.\1.1.\2"),
    (r"encoder\.downsample_convs\.(\d+)\.0\.cv(\d)\.(.+)", r"model.encoder.downsample_convs.\1.conv\2.\3"),
    (r"encoder\.(fpn|pan)_blocks\.(\d+)\.cv1\.(.+)", r"model.encoder.\1_blocks.\2.conv1.\3"),
    (r"encoder\.(fpn|pan)_blocks\.(\d+)\.cv2\.0\.(.+)", r"model.encoder.\1_blocks.\2.csp_rep1.\3"),
    (r"encoder\.(fpn|pan)_blocks\.(\d+)\.cv2\.1\.(.+)", r"model.encoder.\1_blocks.\2.conv2.\3"),
    (r"encoder\.(fpn|pan)_blocks\.(\d+)\.cv3\.0\.(.+)", r"model.encoder.\1_blocks.\2.csp_rep2.\3"),
    (r"encoder\.(fpn|pan)_blocks\.(\d+)\.cv3\.1\.(.+)", r"model.encoder.\1_blocks.\2.conv3.\3"),
    (r"encoder\.(fpn|pan)_blocks\.(\d+)\.cv4\.(.+)", r"model.encoder.\1_blocks.\2.conv4.\3"),
    (r"encoder\.(.+)", r"model.encoder.\1"),
    (r"decoder\.(up|reg_scale)", r"model.decoder.\1"),
    (r"decoder\.decoder\.layers\.(\d+)\.cross_attn\.(sampling_offsets|attention_weights|value_proj|output_proj)\.(\w+)",
     r"model.decoder.layers.\1.encoder_attn.\2.\3"),
    (r"decoder\.decoder\.layers\.(\d+)\.cross_attn\.num_points_scale",
     r"model.decoder.layers.\1.encoder_attn.num_points_scale"),
    (r"decoder\.decoder\.layers\.(\d+)\.norm1\.(\w+)", r"model.decoder.layers.\1.self_attn_layer_norm.\2"),
    (r"decoder\.decoder\.layers\.(\d+)\.norm2\.(\w+)", r"model.decoder.layers.\1.encoder_attn_layer_norm.\2"),
    (r"decoder\.decoder\.layers\.(\d+)\.norm3\.(\w+)", r"model.decoder.layers.\1.final_layer_norm.\2"),
    (r"decoder\.decoder\.layers\.(\d+)\.linear1\.(\w+)", r"model.decoder.layers.\1.fc1.\2"),
    (r"decoder\.decoder\.layers\.(\d+)\.linear2\.(\w+)", r"model.decoder.layers.\1.fc2.\2"),
    (r"decoder\.decoder\.layers\.(.+)", r"model.decoder.layers.\1"),
    (r"decoder\.decoder\.lqe_layers\.(.+)", r"model.decoder.lqe_layers.\1"),
    (r"decoder\.dec_score_head\.(.+)", r"model.decoder.class_embed.\1"),
    (r"decoder\.dec_bbox_head\.(.+)", r"model.decoder.bbox_embed.\1"),
    (r"decoder\.pre_bbox_head\.(.+)", r"model.decoder.pre_bbox_head.\1"),
    (r"decoder\.input_proj\.(\d+)\.conv\.weight", r"model.decoder_input_proj.\1.0.weight"),
    (r"decoder\.input_proj\.(\d+)\.norm\.(\w+)", r"model.decoder_input_proj.\1.1.\2"),
    (r"decoder\.denoising_class_embed\.(.+)", r"model.denoising_class_embed.\1"),
    (r"decoder\.query_pos_head\.(.+)", r"model.decoder.query_pos_head.\1"),
    (r"decoder\.enc_output\.proj\.(.+)", r"model.enc_output.0.\1"),
    (r"decoder\.enc_output\.norm\.(.+)", r"model.enc_output.1.\1"),
    (r"decoder\.enc_score_head\.(.+)", r"model.enc_score_head.\1"),
    (r"decoder\.enc_bbox_head\.(.+)", r"model.enc_bbox_head.\1"),
]
_DFINE_RULES = [(re.compile(pattern), repl) for pattern, repl in _DFINE_RULE_TEXT]


@dataclass
class OriginalCheckpoint:
    model: Any  # transformers model, eval mode, float32, on CPU
    class_names: list[str] | None  # names of the real classes, if the file or COCO defines them
    class_ids: list[int] | None  # logit columns that are real classes; None = all columns
    input_size: int | None  # square input size if the file records it


def load_original(path, family, variant, trust=False) -> OriginalCheckpoint:
    """Load an RF-DETR or D-FINE file from its authors' repository, in safe mode unless trusted."""
    if family not in VARIANTS:
        raise ValueError(f"family must be 'rfdetr' or 'dfine', not {family!r}.")
    if variant not in VARIANTS[family]:
        raise ValueError(f"{family} sizes are {', '.join(VARIANTS[family])}, not {variant!r}.")
    p = check_weights_path(path, (".pth", ".pt", ".ckpt"))
    if family == "rfdetr":
        return _load_rfdetr(p, variant, trust)
    return _load_dfine(p, variant, trust)


def _load_rfdetr(path, variant, trust):
    ckpt = load_checkpoint(path, trust=trust, safe_globals=(argparse.Namespace,))
    if not isinstance(ckpt, dict):
        raise ValueError(f"{path.name} is not an RF-DETR checkpoint.")  # noqa: TRY004
    if "model" in ckpt:
        sd, args = ckpt["model"], ckpt.get("args")
    elif "state_dict" in ckpt:  # PyTorch Lightning .ckpt
        sd = {}
        for key, value in ckpt["state_dict"].items():
            if key.startswith("model."):
                sd[key[len("model.") :].removeprefix("_orig_mod.")] = value
        args = ckpt.get("args", ckpt.get("hyper_parameters"))
    else:
        raise ValueError(f"{path.name} has no 'model' or 'state_dict' entry.")
    # newer rfdetr releases save an empty keypoint mask with detection models
    mask = sd.get("_kp_active_mask")
    if mask is not None and mask.numel() == 0:
        sd = {k: v for k, v in sd.items() if k != "_kp_active_mask"}
    _check_family(path, sd, "rfdetr")
    if any("segmentation_head" in k or "keypoint" in k for k in sd) or _arg(
        args, "segmentation_head"
    ) or _arg(args, "use_grouppose_keypoints"):
        raise ValueError(
            f"{path.name} is a segmentation or keypoint model. Only detection models are "
            "supported."
        )
    if "class_embed.weight" not in sd:
        raise ValueError(f"{path.name} has no RF-DETR class head (class_embed.weight).")
    rows = int(sd["class_embed.weight"].shape[0])
    class_ids, class_names = _rfdetr_classes(rows, _arg(args, "class_names"))
    resolution = _arg(args, "resolution")
    model = _instantiate("rfdetr", variant, sd, rows, path.name)
    if resolution is None:
        resolution = model.config.backbone_config.image_size
    return OriginalCheckpoint(model, class_names, class_ids, int(resolution))


def _rfdetr_classes(rows, names):
    """Map RF-DETR's head columns to classes.

    The official COCO head has 91 columns indexed by COCO category id. A custom head has
    num_classes classes in columns 0..num_classes-1, and its last column is the no-object
    column. Names given in the file follow the custom layout.
    """
    coco = load_coco_names()
    names = list(names) if isinstance(names, (list, tuple)) and names else None
    if rows == 91 and names in (None, coco):
        return list(COCO_IDS), coco
    if names is not None and len(names) < rows and all(isinstance(n, str) for n in names):
        # upstream leaves the columns past the last name unnamed
        names += [f"class_{i}" for i in range(len(names), rows - 1)]
        return list(range(rows - 1)), names
    return list(range(rows - 1)), None


def _load_dfine(path, variant, trust):
    ckpt = load_checkpoint(path, trust=trust, safe_globals=(argparse.Namespace,))
    if not isinstance(ckpt, dict):
        raise ValueError(f"{path.name} is not a D-FINE checkpoint.")  # noqa: TRY004
    if isinstance(ckpt.get("ema"), dict) and isinstance(ckpt["ema"].get("module"), dict):
        sd = ckpt["ema"]["module"]
    elif "model" in ckpt:
        sd = ckpt["model"]
    else:
        sd = ckpt
    if not sd or not all(hasattr(v, "shape") for v in sd.values()):
        raise ValueError(f"{path.name} has no D-FINE state dict.")
    sd = {k.removeprefix("module."): v for k, v in sd.items()}
    _check_family(path, sd, "dfine")
    key = "decoder.dec_score_head.0.weight"
    if key not in sd:
        raise ValueError(f"{path.name} has no D-FINE class head ({key}).")
    rows = int(sd[key].shape[0])
    names = load_coco_names() if rows == 80 else None
    model = _instantiate("dfine", variant, _dfine_state(sd), rows, path.name)
    size = None
    if "decoder.anchors" in sd:
        from .identify import dfine_input_size

        size = dfine_input_size(int(sd["decoder.anchors"].shape[1]), model.config.num_feature_levels)
    return OriginalCheckpoint(model, names, None, size)


def _check_family(path, sd, family):
    own = any(k.startswith(_OWN_PREFIXES[family]) for k in sd)
    other = "dfine" if family == "rfdetr" else "rfdetr"
    if not own and any(k.startswith(_OWN_PREFIXES[other]) for k in sd):
        raise ValueError(
            f"{path.name} looks like {_NAMED[other]} checkpoint, not {_TITLE[family]}. "
            f"Load it with a name such as {other}-n."
        )


def _dfine_state(sd):
    """Rename an original D-FINE state dict and split its combined attention projections."""
    flat = {}
    for key, value in sd.items():
        if _DROPPED.fullmatch(key):
            continue
        m = re.fullmatch(r"(.+)\.self_attn\.in_proj_(weight|bias)", key)
        if m:
            parts = value.chunk(3, dim=0)
            for name, part in zip(("q_proj", "k_proj", "v_proj"), parts):
                flat[f"{m.group(1)}.self_attn.{name}.{m.group(2)}"] = part
        else:
            flat[key] = value
    return {_dfine_name(key): value for key, value in flat.items()}


def _dfine_name(key):
    for pattern, repl in _DFINE_RULES:
        m = pattern.fullmatch(key)
        if m:
            return m.expand(repl)
    return key


def _arg(args, name):
    if args is None:
        return None
    if isinstance(args, dict):
        return args.get(name)
    return getattr(args, name, None)


def _instantiate(family, variant, sd, rows, name):
    """Build the transformers model and load sd into it strictly."""
    model, problems = _try_load(family, variant, sd, rows)
    if not problems:
        # RF-DETR m and l differ only in the resolution they were trained at
        same = _same_network(variant, model.config) if family == "rfdetr" else None
        if same is None:
            return model
        raise ValueError(
            f"{name} was trained at the resolution of {family}-{same}, not {family}-{variant}. "
            f"Load it with the name {family}-{same}."
        )
    for other in VARIANTS[family]:
        if other != variant and not _try_load(family, other, sd, rows)[1]:
            raise ValueError(
                f"{name} does not fit {family}-{variant}, but it does fit {family}-{other}. "
                f"Load it with the name {family}-{other}."
            )
    raise ValueError(f"{name} does not fit {family}-{variant}: {problems}.")


def _try_load(family, variant, sd, rows):
    """Return (model, problems). problems is empty only when every tensor loaded."""
    import transformers

    from .detr import _quiet_loading

    config = _config(family, variant, rows)
    if family == "rfdetr":
        config.backbone_config.image_size = _trained_size(sd, config)
    cls = getattr(transformers, CLASS_HEADS[family])
    with _quiet_loading():
        model, info = cls.from_pretrained(
            None,
            config=config,
            state_dict=dict(sd),
            output_loading_info=True,
            ignore_mismatched_sizes=True,
        )
    problems = []
    missing = [k for k in info["missing_keys"] if not k.endswith("num_batches_tracked")]
    for label, keys in (("missing", missing), ("unexpected", info["unexpected_keys"])):
        if keys:
            problems.append(f"{len(keys)} {label} (e.g. {', '.join(sorted(keys)[:3])})")
    if info["mismatched_keys"]:
        first = min(info["mismatched_keys"], key=lambda m: m[0])
        problems.append(
            f"{len(info['mismatched_keys'])} mismatched shapes (e.g. {first[0]}: file "
            f"{tuple(first[1])}, model {tuple(first[2])})"
        )
    return model, problems


def _trained_size(sd, config):
    """Resolution the position embedding was trained at, which custom training can change."""
    table = sd.get("backbone.0.encoder.encoder.embeddings.position_embeddings")
    if table is None:
        return config.backbone_config.image_size
    side = math.isqrt(table.shape[1] - 1)
    if side * side != table.shape[1] - 1:
        return config.backbone_config.image_size
    return side * config.backbone_config.patch_size


def _same_network(variant, config):
    """Another RF-DETR size with the same layers whose standard resolution this file has."""
    size, layers = config.backbone_config.image_size, config.decoder_layers
    standard = {v: _config("rfdetr", v, config.num_labels) for v in VARIANTS["rfdetr"]}
    if standard[variant].backbone_config.image_size == size:
        return None
    for v, cfg in standard.items():
        if cfg.decoder_layers == layers and cfg.backbone_config.image_size == size:
            return v if v != variant else None
    return None


def _config(family, variant, rows):
    from .detr import load_config

    return load_config(family, variant, num_labels=rows)
