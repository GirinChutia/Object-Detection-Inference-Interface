"""YOLOv7: ODII's own network code, loading the ``v7.pt`` that MultimediaTechLab/YOLO publishes."""

from __future__ import annotations

import pickle
import typing

from ..pipeline import Pipeline
from ..post.yolo_nms import YoloNMS
from ..pre.letterbox import Letterbox
from ..stages import ModelStage
from ..weights import check_weights_path, load_checkpoint

WEIGHTS_URL = "https://github.com/MultimediaTechLab/YOLO/releases/download/v1.0-alpha/v7.pt"
_NOT_SUPPORTED = (
    "{name} is not a MultimediaTechLab/YOLO YOLOv7 file. Files from the GPL WongKinYiu/yolov7 "
    "repository are not supported. Download v7.pt from " + WEIGHTS_URL + " or export your model "
    "to ONNX and load that."
)


def load_state_dict(path, trust: bool, not_supported: str) -> dict:
    """A plain ``{name: tensor}`` file, read in PyTorch's safe mode."""
    import torch

    # these files name typing.OrderedDict, which older PyTorch can't be told to allow
    if not trust and not hasattr(torch.serialization, "safe_globals"):
        raise ValueError(f"{path.name} needs PyTorch 2.5 or later; you have {torch.__version__}.")
    try:
        state = load_checkpoint(path, trust=trust, safe_globals=(typing.OrderedDict,))
    except (ValueError, RuntimeError, pickle.UnpicklingError, ModuleNotFoundError) as exc:
        raise ValueError(not_supported.format(name=path.name)) from exc
    if not isinstance(state, dict) or not all(hasattr(v, "shape") for v in state.values()):
        raise ValueError(not_supported.format(name=path.name))
    return state


def build(variant: str = "", *, weights=None, device="auto", class_names=None, size: int = 640,
          dtype: str = "fp32", trust: bool = False, **_):
    from ._heads import AnchorDecoder, class_names_for
    from ._yolo7_net import ANCHORS, YOLOv7

    path = check_weights_path(weights, ".pt", WEIGHTS_URL)
    state = load_state_dict(path, trust, _NOT_SUPPORTED)
    head = state.get("105.heads.0.head_conv.weight")
    if head is None:
        raise ValueError(_NOT_SUPPORTED.format(name=path.name))
    count = head.shape[0] // 3 - 5
    names = class_names_for(class_names, count)
    try:
        net = YOLOv7({key: tuple(value.shape) for key, value in state.items()})
        net.load_state_dict({f"layers.{key}": value for key, value in state.items()})
    except (KeyError, RuntimeError) as exc:
        raise ValueError(_NOT_SUPPORTED.format(name=path.name)) from exc
    model = AnchorDecoder(net, ANCHORS, [1.0] * len(ANCHORS), "v7").eval()
    stage = ModelStage(model, input_format="rgb_float01_nchw",
                       output_format="yolo_xywh_obj_cls", num_classes=count, dtype=dtype)
    return Pipeline(Letterbox(size), stage, YoloNMS(), class_names=names, device=device,
                    dtype=dtype)
