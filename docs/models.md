# Built-in models

Load a built-in model with `odii.load(name, weights=...)`. ODII downloads weights only when you pass a Hugging Face ID, which works for RF-DETR and D-FINE. For the other models, get the COCO checkpoint from the link in this table.

| Name | Weights | Input | Boxes | NMS | Checkpoints | Weights license |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| `rfdetr-n` `-s` `-m` `-l` | Hub ID, folder, or `.pth` | 384, 512, 576, 704 | float | none | [Roboflow](https://huggingface.co/Roboflow) | See [roboflow/rf-detr](https://github.com/roboflow/rf-detr) |
| `dfine-n` `-s` `-m` `-l` `-x` | Hub ID, folder, or `.pth` | 640 | float | none | [ustc-community](https://huggingface.co/ustc-community) | See [Peterande/D-FINE](https://github.com/Peterande/D-FINE) |
| `yolox-s` `-m` `-l` `-x` | `.pth` | 640 | float | class-agnostic | [YOLOX releases](https://github.com/Megvii-BaseDetection/YOLOX#benchmark) | See [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) |
| `yolov3` | `.weights` | 416 | float | per class | [yolov3.weights](https://pjreddie.com/media/files/yolov3.weights) | See [pjreddie/darknet](https://github.com/pjreddie/darknet) |
| `yolov4` | `.weights` | 608 (cfg) | float | per class | [Darknet](https://github.com/AlexeyAB/darknet#pre-trained-models) | See [AlexeyAB/darknet](https://github.com/AlexeyAB/darknet) |
| `yolov7` | `.pt` | 640 | float | per class | [v7.pt](https://github.com/MultimediaTechLab/YOLO/releases/tag/v1.0-alpha) | See [WongKinYiu/yolov7](https://github.com/WongKinYiu/yolov7) |
| `yolov9-t` `-s` `-m` `-c` | `.pt` | 640 | float | per class | [MultimediaTechLab/YOLO](https://github.com/MultimediaTechLab/YOLO/releases/tag/v1.0-alpha) | See [WongKinYiu/yolov9](https://github.com/WongKinYiu/yolov9) |

ODII returns `float32` boxes. Every model defaults to `conf=0.5` and `iou=0.45`, and older names such as `yolox_s` still work. YOLOv3 pads the image with gray and YOLOv4 stretches it, as Darknet does.

We've tested all seven model families on the CPU and on Apple silicon (MPS). Results on the two can differ by about 1 pixel and 0.001 in score. We haven't tested CUDA.

## RF-DETR and D-FINE

RF-DETR and D-FINE need the `detr` extra, which installs Hugging Face `transformers` and PyTorch 2.6 or later. From a clone, run `pip install -e ".[detr]"`.

```python
det = odii.load("rfdetr-s", weights="Roboflow/rf-detr-small")          # downloads once, then uses the cache
det = odii.load("dfine-n", weights="ustc-community/dfine-nano-coco")
det = odii.load("dfine-n", weights="dfine_n_coco.pth")                 # the authors' own file
```

We measured accuracy on 500 random COCO val2017 images, with the default settings of `odii eval`:

| Model | AP | Small objects | Large objects |
| :--- | ---: | ---: | ---: |
| `yolox-s` | 42.5 | 24.1 | 61.5 |
| `yolov7` | 52.8 | 34.5 | 73.4 |
| `yolov9-t` | 40.9 | 20.1 | 64.4 |
| `yolov9-s` | 48.4 | 27.8 | 70.3 |
| `yolov9-m` | 53.0 | 35.1 | 72.0 |
| `yolov9-c` | 53.3 | 35.1 | 72.2 |
| `dfine-n` | 45.1 | 26.2 | 68.9 |
| `dfine-s` | 50.5 | 31.3 | 71.1 |
| `rfdetr-n` | 50.3 | 27.7 | 78.3 |
| `rfdetr-s` | 55.3 | 34.0 | 78.8 |

The table leaves out YOLOv3 and YOLOv4. Their Darknet weights score far above the published figures here (52.3 for YOLOv4), which suggests that their training data included some of these images.

The other sizes load and find sensible boxes, but we haven't measured their accuracy. In rough timings on an Apple M5, the nano and small models took 1.4 to 2 times as long as `yolox-s` on MPS. Run `odii bench` on your own machine before you choose.

These models don't use NMS, so `iou` has no effect on the model itself. Tiling, TTA, and ensembles still use it to merge boxes.

To change the input size, pass `size=`, for example `odii.load("rfdetr-n", weights=..., size=512)`. If the model can't take that size, ODII warns you and rounds up to the next one it can, which is a multiple of 32 for most models.

An RF-DETR `.pth` file can come from custom training, including at another resolution, and ODII reads the class names from the file. If the file has 90 classes and no names, ODII can't tell it from the COCO model and uses the COCO names, so pass `class_names=`. D-FINE `.pth` files don't record class names or the input size. For a custom D-FINE model, pass `class_names=`, and also `size=` if you didn't train at 640.

ODII doesn't support segmentation or keypoint models, or the RF-DETR sizes that aren't under Apache-2.0 (Atto, Femto, Pico, XL, and 2XL).

> [!NOTE]
> The D-FINE authors warn that files trained on Objects365 (with `obj365` or `obj2coco` in the name) may be subject to that dataset's terms. The IDs that `odii models` lists are the COCO-only versions.

## YOLO-style ONNX files

`odii.load("best.onnx")` reads the file and picks the postprocessing from its output shape:

| Output shape | Meaning | Tested with |
| :--- | :--- | :--- |
| `(batch, boxes, 5 + classes)` | Center boxes, objectness, and class scores | YOLOv5 |
| `(batch, 4 + classes, boxes)` | Center boxes and class scores | YOLOv8, YOLO11, YOLO26 |
| `(batch, boxes, 6)` | Corner boxes, score, and class, already de-duplicated | YOLOv10 |

The model must take a square RGB image, letterboxed and scaled to the range 0 to 1, as Ultralytics exports do. ODII refuses non-square inputs, and segmentation, pose, and classification models.

ODII reads the class names and input size from the file. If the file doesn't name its classes, pass `class_names=`. If its input size is variable, you can set one with `size=`. The third layout doesn't need NMS, so `iou` has no effect on it.

`det.weights_license` is the license that the file declares, or `None`.

On the command line, `odii predict best.onnx photo.jpg` works without `--weights`.

## Custom-trained checkpoints

For YOLOv7 and YOLOv9, pass `class_names=` as a list or a `.names` file. ODII checks its length against the checkpoint. YOLOv3 and YOLOv4 accept `config="my.cfg"`, and YOLOX accepts `exp="my_exp.py"`. If a non-COCO model has no names, ODII warns you and uses `class_0`, `class_1`, and so on.

> [!WARNING]
> ODII loads checkpoints in PyTorch's safe mode. It refuses a file that needs to run code unless you pass `trust=True` (or `--trust` on the command line). Do that only for files from a source you trust. Keep PyTorch up to date, because safe mode has had security fixes.

## Changes from 0.1.x

- ODII no longer includes YOLOv6, because its code is GPL-3.0.
- YOLOv7 needs `v7.pt` from MultimediaTechLab/YOLO. To use a `yolov7.pt` from WongKinYiu/yolov7, export it to ONNX in that repository and load the `.onnx` file.
- YOLOv3 loads `.weights` files only.
- YOLOv3 and YOLOv7 detections differ a little, and YOLOv3 gives one class per box.
- If you exported bundles for YOLOv3, YOLOv4, or YOLOv7, export them again. YOLOv6 bundles no longer work.

## Swap a step

You can replace the preprocessor, model, or postprocessor of a loaded detector. For example, this runs YOLOv7 at a larger input size:

```python
from odii.pre import Letterbox

det.pre = Letterbox(size=1280)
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
