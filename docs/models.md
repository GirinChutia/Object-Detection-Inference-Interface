# Built-in models

Load a built-in model with `odii.load(name, weights=...)`. ODII doesn't download weights, so get the COCO checkpoints from the links in this table.

| Name | Weights | Input | Boxes | NMS | Checkpoints | License |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| `yolox-s` `-m` `-l` `-x` | `.pth` | 640 | float | class-agnostic | [YOLOX releases](https://github.com/Megvii-BaseDetection/YOLOX#benchmark) | Apache-2.0 |
| `yolov3` | `.weights` | 416 | int | per class | [yolov3.weights](https://pjreddie.com/media/files/yolov3.weights) | GPL-3.0 |
| `yolov4` | `.weights` | 608 (cfg) | int | per class | [Darknet](https://github.com/AlexeyAB/darknet#pre-trained-models) | Apache-2.0 |
| `yolov6` `-n` `-s` `-m` `-l` | `.pt` | 640 | int | per class | [YOLOv6 releases](https://github.com/meituan/YOLOv6#benchmark) | GPL-3.0 |
| `yolov7` | `.pt` | 640 | int | class-agnostic | [YOLOv7 releases](https://github.com/WongKinYiu/yolov7#performance) | GPL-3.0 |

Each model keeps the pre- and postprocessing of its original project, including how it rounds boxes (the **Boxes** column). ODII returns `float32` boxes either way. Every model defaults to `conf=0.5` and `iou=0.45`, and older names such as `yolox_s` still work.

All five models are tested on CPU and Apple silicon (MPS), where results can differ by about 1 pixel and 0.001 in score. CUDA is untested.

## Custom-trained checkpoints

For YOLOv6 and YOLOv7, pass `class_names=` as a list or a `.names` file. ODII checks its length against the checkpoint. YOLOv3 and YOLOv4 accept `config="my.cfg"`, and YOLOX accepts `exp="my_exp.py"`. If a non-COCO model has no names, ODII warns you and uses `class_0`, `class_1`, and so on.

> [!WARNING]
> ODII loads checkpoints in PyTorch's safe mode. YOLOv6 and YOLOv7 files are pickled models, so they need `trust=True` (or `--trust` on the command line). Trusting a file lets it run code, so only do this for files whose source you trust. Use a recent PyTorch too, because safe mode itself has had security fixes.

## Swap a step

You can replace the preprocessor, model, or postprocessor of a loaded detector. For example, this runs YOLOv7 at a larger input size:

```python
from odii.models.yolov7 import Yolov7Preprocessor

det.pre = Yolov7Preprocessor(size=1280)
```

ODII checks that the new step fits the others and raises an error if it doesn't. The [custom models guide](custom-models.md) explains how the check works.

## Wrap a torchvision model

A detector from another library needs a postprocessor that turns its output into `Detections`. This one wraps Faster R-CNN:

```python
import odii
from odii import Detections, Pipeline
from odii.pre import Letterbox
from odii.stages import Postprocessor
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn as faster_rcnn


class FasterRCNNPost(Postprocessor):
    def __call__(self, raw, meta, conf, iou):
        out = raw[0]                                      # torchvision already applied NMS
        keep = out["scores"] >= conf
        boxes = out["boxes"][keep].cpu().numpy()
        boxes = (boxes - [*meta.pad, *meta.pad]) / meta.ratio[0]   # back to original pixels
        return Detections(boxes, out["scores"][keep].cpu().numpy(), out["labels"][keep].cpu().numpy())


det = Pipeline(Letterbox(640), faster_rcnn(weights="DEFAULT"), FasterRCNNPost())
dets = det("tests/images/test_image.jpg")
tiled = odii.tiled(det)
```

Pass `class_names=[...]` to `Pipeline` to get label names.

You can also skip `Pipeline`. Tiling, TTA, ensembles, streaming, and `odii.diff` accept any callable that takes an image or a list of images, plus `conf` and `iou`, and returns `Detections`.
