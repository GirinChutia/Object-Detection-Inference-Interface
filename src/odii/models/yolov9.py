"""YOLOv9 (t, s, m, c): ODII's own network code, loading the files MultimediaTechLab/YOLO publishes.
"""

from __future__ import annotations

from ..pipeline import Pipeline
from ..post.yolo_nms import YoloNMS
from ..pre.letterbox import Letterbox
from ..stages import ModelStage
from ..weights import check_weights_path
from .yolov7 import load_state_dict

WEIGHTS_URL = "https://github.com/MultimediaTechLab/YOLO/releases/tag/v1.0-alpha"
_NOT_SUPPORTED = (
    "{name} is not a MultimediaTechLab/YOLO YOLOv9 file of this size. Download v9-t/s/m/c.pt "
    "from " + WEIGHTS_URL + "."
)

# (channels of the first layer, whether layer 2 has the larger blocks) tells the sizes apart
_SIZES = {"t": (16, False), "s": (32, False), "m": (32, True), "c": (64, True)}


def build(variant: str, *, weights=None, device="auto", class_names=None, size: int = 640,
          dtype: str = "fp32", trust: bool = False, **_):
    from ._heads import class_names_for
    from ._yolo9_net import LAYERS, YOLOv9

    path = check_weights_path(weights, ".pt", WEIGHTS_URL)
    state = load_state_dict(path, trust, _NOT_SUPPORTED)
    head = state.get("22.heads.0.class_conv.2.weight")
    if head is None:
        raise ValueError(_NOT_SUPPORTED.format(name=path.name))
    count = head.shape[0]
    names = class_names_for(class_names, count)
    # layers 23 and up only help training; anc2vec holds the fixed bin numbers
    state = {
        key: value for key, value in state.items()
        if int(key.partition(".")[0]) in LAYERS and "anc2vec" not in key
    }
    shapes = {key: tuple(value.shape) for key, value in state.items()}
    size_of_file = (shapes.get("0.conv.weight", (0,))[0], "2.conv2.0.conv1.conv.weight" in shapes)
    if size_of_file != _SIZES[variant]:
        raise ValueError(_NOT_SUPPORTED.format(name=path.name))
    try:
        net = YOLOv9(shapes)
        net.load_state_dict({f"layers.{key}": value for key, value in state.items()})
    except (KeyError, RuntimeError) as exc:
        raise ValueError(_NOT_SUPPORTED.format(name=path.name)) from exc
    stage = ModelStage(net.eval(), input_format="rgb_float01_nchw",
                       output_format="yolo_xywh_obj_cls", num_classes=count, dtype=dtype)
    return Pipeline(Letterbox(size), stage, YoloNMS(), class_names=names, device=device,
                    dtype=dtype)
