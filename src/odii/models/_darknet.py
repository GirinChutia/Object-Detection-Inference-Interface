"""Shared loading for YOLOv3 and YOLOv4: a Darknet .cfg plus a .weights file."""

from __future__ import annotations

from importlib.resources import as_file, files
from pathlib import Path

from ..pipeline import Pipeline
from ..post.yolo_nms import YoloNMS
from ..stages import ModelStage, Preprocessor
from ..weights import check_weights_path


def build_darknet(
    name: str,
    pre_for,
    *,
    weights,
    weights_url: str,
    config,
    class_names,
    device,
    dtype,
) -> Pipeline:
    """``pre_for(width, height)`` returns the preprocessor for the cfg's input size."""
    from .._vendor.darknet.cfg import parse_cfg_file
    from .._vendor.darknet.net import DarknetNet
    from ._heads import AnchorDecoder, class_names_for

    path = check_weights_path(weights, ".weights", weights_url)
    if config is not None:
        if not Path(config).is_file():
            raise FileNotFoundError(f"Darknet cfg not found: {config}")
        net = DarknetNet(*parse_cfg_file(config))
    else:
        with as_file(files("odii").joinpath(f"data/cfg/{name}.cfg")) as bundled:
            net = DarknetNet(*parse_cfg_file(bundled))
    if not net.heads:
        raise ValueError("The cfg has no [yolo] sections.")
    count = net.heads[0].num_classes
    new_coords = {h.new_coords for h in net.heads}
    if len(new_coords) > 1:
        raise ValueError("new_coords differs between the [yolo] sections of the cfg.")
    names = class_names_for(class_names, count)
    net.load_darknet_weights(path)
    model = AnchorDecoder(
        net, [h.anchors for h in net.heads], [h.scale_x_y for h in net.heads],
        "new_coords" if new_coords.pop() else "darknet",
    ).eval()
    stage = ModelStage(
        model, input_format="rgb_float01_nchw", output_format="yolo_xywh_obj_cls",
        num_classes=count, dtype=dtype,
    )
    pre: Preprocessor = pre_for(net.input_width, net.input_height)
    return Pipeline(pre, stage, YoloNMS(), class_names=names, device=device, dtype=dtype)
