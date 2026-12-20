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
        license="Apache-2.0",
    )

_add("yolov7", "yolov7", family="yolov7", variant="", input_size=640, weights_ext=".pt",
     weights_url="https://github.com/WongKinYiu/yolov7#performance", license="GPL-3.0")

for _v in ("n", "s", "m", "l", ""):
    _add(f"yolov6-{_v}" if _v else "yolov6", "yolov6",
         aliases=(f"yolov6{_v}",) if _v else (), family="yolov6", variant=_v,
         input_size=640, weights_ext=".pt", weights_url="https://github.com/meituan/YOLOv6#benchmark",
         license="GPL-3.0")

_add("yolov4", "yolov4", family="yolov4", variant="", input_size=608, weights_ext=".weights",
     weights_url="https://github.com/AlexeyAB/darknet#pre-trained-models", license="Apache-2.0")

_add("yolov3", "yolov3", family="yolov3", variant="", input_size=416, weights_ext=".weights",
     weights_url="https://pjreddie.com/media/files/yolov3.weights", license="GPL-3.0")
