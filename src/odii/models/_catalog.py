"""Built-in model catalogue. Factories import their model module only when called,
so listing models never imports torch or vendored code."""

from ..registry import _REGISTRY, register


def _lazy(module: str, **fixed):
    def factory(**kw):
        import importlib

        return importlib.import_module(f"odii.models.{module}").build(**fixed, **kw)

    return factory


# Verified on the maintainer's machine (see tests/test_parity.py); CUDA has not been tested.
DEVICES = {"cpu": "verified", "mps": "verified", "cuda": "untested"}


def _add(name, module, **meta):
    meta.setdefault("devices", DEVICES)
    if name not in _REGISTRY:
        register(name, _lazy(module, variant=meta["variant"]), **meta)


for _v, _size in (("s", 640), ("m", 640), ("l", 640), ("x", 640)):
    _add(
        f"yolox-{_v}", "yolox", aliases=(f"yolox_{_v}",), family="yolox", variant=_v,
        input_size=_size, weights_ext=".pth",
        weights_url="https://github.com/Megvii-BaseDetection/YOLOX#benchmark",
        license="see https://github.com/Megvii-BaseDetection/YOLOX",
    )

_MTL = "https://github.com/MultimediaTechLab/YOLO/releases/tag/v1.0-alpha"

_add("yolov7", "yolov7", family="yolov7", variant="", input_size=640, weights_ext=".pt",
     weights_url=_MTL,
     license="see https://github.com/WongKinYiu/yolov7")

for _v in ("t", "s", "m", "c"):
    _add(f"yolov9-{_v}", "yolov9", family="yolov9", variant=_v, input_size=640,
         weights_ext=".pt", weights_url=_MTL,
         license="see https://github.com/WongKinYiu/yolov9")

_add("yolov4", "yolov4", family="yolov4", variant="", input_size=608, weights_ext=".weights",
     weights_url="https://github.com/AlexeyAB/darknet#pre-trained-models",
     license="see https://github.com/AlexeyAB/darknet")

_add("yolov3", "yolov3", family="yolov3", variant="", input_size=416, weights_ext=".weights",
     weights_url="https://pjreddie.com/media/files/yolov3.weights",
     license="see https://github.com/pjreddie/darknet")


DETR_HUB_IDS: dict[str, str] = {}
DETR_SIZES: dict[str, int] = {}
_DETR_REPOS = {"rfdetr": "roboflow/rf-detr", "dfine": "Peterande/D-FINE"}


def _add_detr(name, family, variant, input_size, hub_id, aliases, **meta):
    DETR_HUB_IDS[name], DETR_SIZES[name] = hub_id, input_size
    if name not in _REGISTRY:
        register(
            name, _lazy("detr", family=family, variant=variant), aliases=aliases,
            family=family, variant=variant, input_size=input_size, devices=DEVICES,
            weights_ext="Hub ID, folder or .pth", hub_id=hub_id,
            weights_url=f"https://huggingface.co/{hub_id}", license="see https://github.com/" + _DETR_REPOS[family], **meta,
        )


for _v, _long, _size in (("n", "nano", 384), ("s", "small", 512), ("m", "medium", 576),
                         ("l", "large", 704)):
    _add_detr(
        f"rfdetr-{_v}", "rfdetr", _v, _size, f"Roboflow/rf-detr-{_long}",
        (f"rfdetr-{_long}", f"rf-detr-{_v}", f"rf-detr-{_long}"),
    )

for _v, _long in (("n", "nano"), ("s", "small"), ("m", "medium"), ("l", "large"),
                  ("x", "xlarge")):
    _add_detr(
        f"dfine-{_v}", "dfine", _v, 640, f"ustc-community/dfine-{_long}-coco",
        (f"dfine-{_long}", f"d-fine-{_v}", f"d-fine-{_long}"),
    )
