# Built-in models

Load a built-in model with `odii.load(name, weights=...)`. ODII downloads weights only when you pass a Hugging Face ID, which works for RF-DETR and D-FINE. For the other models, get the COCO checkpoint from the link in this table.

| Name | Weights | Input | Boxes | NMS | Checkpoints | Weights license |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| `rfdetr-n` `-s` `-m` `-l` | Hub ID, folder, or `.pth` | 384, 512, 576, 704 | float | none | [Roboflow](https://huggingface.co/Roboflow) | See [roboflow/rf-detr](https://github.com/roboflow/rf-detr) |
| `dfine-n` `-s` `-m` `-l` `-x` | Hub ID, folder, or `.pth` | 640 | float | none | [ustc-community](https://huggingface.co/ustc-community) | See [Peterande/D-FINE](https://github.com/Peterande/D-FINE) |
| `fasterrcnn-r50` `-r50v2` `-mobilenet` `-mobilenet-320` | `.pth` | 800, or 320 for `-mobilenet-320` (shorter side) | float | per class | [r50](https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth), [r50v2](https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth), [mobilenet](https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth), [mobilenet-320](https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth) | See [pytorch/vision](https://github.com/pytorch/vision) |
| `yolox-s` `-m` `-l` `-x` | `.pth` | 640 | float | class-agnostic | [YOLOX releases](https://github.com/Megvii-BaseDetection/YOLOX#benchmark) | See [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) |
| `yolov3` | `.weights` | 416 | float | per class | [yolov3.weights](https://pjreddie.com/media/files/yolov3.weights) | See [pjreddie/darknet](https://github.com/pjreddie/darknet) |
| `yolov4` | `.weights` | 608 (cfg) | float | per class | [Darknet](https://github.com/AlexeyAB/darknet#pre-trained-models) | See [AlexeyAB/darknet](https://github.com/AlexeyAB/darknet) |
| `yolov7` | `.pt` | 640 | float | per class | [v7.pt](https://github.com/MultimediaTechLab/YOLO/releases/tag/v1.0-alpha) | See [WongKinYiu/yolov7](https://github.com/WongKinYiu/yolov7) |
| `yolov9-t` `-s` `-m` `-c` | `.pt` | 640 | float | per class | [MultimediaTechLab/YOLO](https://github.com/MultimediaTechLab/YOLO/releases/tag/v1.0-alpha) | See [WongKinYiu/yolov9](https://github.com/WongKinYiu/yolov9) |

On the YOLOX page, take the `weights` link of your size in the standard models table, such as `yolox_s.pth`. On the MultimediaTechLab release page, take `v7.pt`, or `v9-t.pt`, `v9-s.pt`, `v9-m.pt` or `v9-c.pt`.

Model weights keep their upstream licenses, separate from ODII's Apache-2.0 license. `v7.pt` and the YOLOv9 weights come from [MultimediaTechLab/YOLO](https://github.com/MultimediaTechLab/YOLO) and mostly correspond to WongKinYiu releases. ODII warns when an `.onnx` file declares GPL or AGPL, such as an export from Ultralytics. Some public training datasets restrict commercial use.

ODII returns `float32` boxes. Every model defaults to `conf=0.5` and `iou=0.45`, and older names such as `yolox_s` still work. YOLOv3 pads the image with gray and YOLOv4 stretches it, as Darknet does.

We've tested all eight model families on the CPU and on Apple silicon (MPS). Results on the two can differ by about 1 pixel and 0.001 in score. We haven't tested CUDA.

## Accuracy

We measured every built-in model on the VOC2007 test set, with the default settings of `odii eval`:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/accuracy.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/accuracy-light.svg">
    <img src="../assets/accuracy-light.svg" alt="AP on Pascal VOC 2007 test for all 24 built-in models, from RF-DETR large at 76.8 to Faster R-CNN MobileNet 320 at 49.2. The table lists each score." width="100%">
  </picture>
</p>

| Model | AP | AP50 | Small objects | Medium objects | Large objects | AP after export |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rfdetr-l` | 76.8 | 93.2 | 40.0 | 64.5 | 84.2 | 76.8 |
| `rfdetr-m` | 76.5 | 93.1 | 36.7 | 62.9 | 83.9 | 76.5 |
| `rfdetr-s` | 75.9 | 92.8 | 39.4 | 61.9 | 83.4 | 75.9 |
| `dfine-x` | 75.8 | 92.6 | 36.3 | 62.4 | 82.6 | 75.8 |
| `dfine-l` | 74.5 | 91.8 | 38.3 | 59.5 | 81.4 | 74.5 |
| `rfdetr-n` | 74.2 | 91.9 | 36.9 | 58.8 | 82.0 | 74.2 |
| `yolov9-c` | 73.0 | 90.4 | 39.5 | 59.8 | 78.8 | 73.0 |
| `dfine-m` | 72.7 | 90.4 | 34.7 | 57.5 | 79.6 | 72.7 |
| `yolov9-m` | 72.0 | 89.8 | 39.3 | 58.1 | 77.8 | 72.0 |
| `yolox-x` | 71.9 | 90.3 | 37.5 | 58.9 | 77.5 | 71.9 |
| `yolov7` | 70.7 | 89.9 | 40.1 | 58.3 | 77.2 | 70.7 |
| `yolox-l` | 70.5 | 89.3 | 31.2 | 57.5 | 76.1 | 70.6 |
| `dfine-s` | 69.9 | 88.3 | 33.5 | 54.1 | 76.9 | 69.9 |
| `yolov9-s` | 69.1 | 87.2 | 32.8 | 53.8 | 74.9 | 69.1 |
| `yolox-m` | 67.9 | 88.3 | 32.8 | 55.1 | 73.0 | 67.9 |
| `dfine-n` | 66.7 | 86.4 | 30.5 | 48.4 | 73.9 | 66.7 |
| `fasterrcnn-r50v2` | 66.5 | 89.2 | 31.9 | 55.0 | 72.0 | |
| `yolov9-t` | 62.8 | 82.3 | 32.2 | 45.9 | 68.5 | 62.8 |
| `yolov4` | 62.6 | 87.0 | 38.4 | 55.0 | 67.9 | 62.6 |
| `yolox-s` | 60.7 | 84.4 | 29.2 | 49.6 | 65.1 | 60.7 |
| `fasterrcnn-mobilenet` | 56.6 | 82.9 | 18.3 | 41.5 | 62.7 | |
| `fasterrcnn-r50` | 53.8 | 81.3 | 25.3 | 45.9 | 58.4 | |
| `yolov3` | 53.1 | 82.5 | 23.1 | 39.2 | 58.5 | 53.1 |
| `fasterrcnn-mobilenet-320` | 49.2 | 75.7 | 4.0 | 25.9 | 58.4 | |

"AP after export" is the FP32 ONNX model running on CoreML. The largest difference from PyTorch was 0.08 AP. We didn't run this test on Faster R-CNN bundles.

AP is the COCO average over IoU 0.50 to 0.95. The models were trained on COCO, and we tested them on the 20 VOC classes without retraining, so don't compare these scores with published COCO or VOC results. We haven't checked whether any of the test photos are also in the COCO training set.

`fasterrcnn-r50` scored lower than `fasterrcnn-mobilenet` here, although torchvision's own COCO scores put it higher (37.0 and 32.8). On 120 of the photos, torchvision's own code gave both models the same scores as ODII.

We ran the tests on December 25 and 26, 2026, on this setup:

| | |
| :--- | :--- |
| Computer | Apple M5 with 10 CPU cores, 10 GPU cores, and 24 GB of memory |
| System | macOS 26.6, Python 3.10.22 |
| PyTorch models | PyTorch 2.14.1 on MPS, transformers 5.20.2 |
| Exported models | ONNX Runtime 1.23.2 with CoreML |
| Image processing | OpenCV 4.9.0 |

To run the same test, use `odii compare voc2007` with the [models you choose](evaluation.md#compare-several-models).

### Reproducing the accuracy table

To rerun the comparison and include exported ONNX bundles, pass the model names and local weight paths to `odii compare`:

```bash
odii compare voc2007 rfdetr-s dfine-s yolox-s=weights/yolox_s.pth yolov9-s=weights/v9-s.pt --export
```

`odii eval` runs with `conf=0.001` and `iou=0.65` and calculates COCO-style AP across all 4,952 images of the Pascal VOC 2007 test set. See [Compare several models](evaluation.md#compare-several-models) for dataset setup and report options.

Results vary by hardware and library version. Moving between CPU and Apple silicon (MPS) or CoreML shifts detections by roughly 1 pixel and 0.001 in score, which can change AP by up to roughly 0.1 (across the 20 exported RF-DETR, D-FINE, and YOLO models, the largest gap between PyTorch and CoreML was 0.08 AP; Faster R-CNN export AP was not measured). Different OpenCV minor versions or runtime versions can also shift scores.

## RF-DETR and D-FINE

RF-DETR and D-FINE need the `detr` extra, which installs Hugging Face `transformers` and PyTorch 2.6 or later. From a clone, run `pip install -e ".[detr]"`.

```python
det = odii.load("rfdetr-s", weights="Roboflow/rf-detr-small")          # downloads once, then uses the cache
det = odii.load("dfine-n", weights="ustc-community/dfine-nano-coco")
det = odii.load("dfine-n", weights="dfine_n_coco.pth")                 # the authors' own file
```

To compare their speed on your machine, use [`odii compare`](evaluation.md#compare-several-models).

These models don't use NMS, so `iou` has no effect on the model itself. Tiling, TTA, and ensembles still use it to merge boxes.

To change the input size, pass `size=`, for example `odii.load("rfdetr-n", weights=..., size=512)`. If the model can't take that size, ODII warns you and rounds up to the next one it can, which is a multiple of 32 for most models.

An RF-DETR `.pth` file can come from custom training, including at another resolution, and ODII reads the class names from the file. If the file has 90 classes and no names, ODII can't tell it from the COCO model and uses the COCO names, so pass `class_names=`. D-FINE `.pth` files record the input size but not the class names, so pass `class_names=` for a custom D-FINE model.

ODII doesn't support segmentation or keypoint models, or the RF-DETR sizes that aren't under Apache-2.0 (Atto, Femto, Pico, XL, and 2XL).

> [!NOTE]
> The D-FINE authors warn that files trained on Objects365 (with `obj365` or `obj2coco` in the name) may be subject to that dataset's terms. The IDs that `odii models` lists are the COCO-only versions.

## Faster R-CNN

These are torchvision's Faster R-CNN models. They need the `torch` extra. ODII doesn't download the weights, so get a `.pth` file from the table and pass its path:

```python
det = odii.load("fasterrcnn-r50v2", weights="fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth")
```

ODII returns at most 100 detections per image, as torchvision does by default. torchvision also defaults to a confidence of 0.05 and an IoU of 0.5. With those values, ODII matched torchvision to within 0.01 pixel and 0.0001 in score on three test photos with all four files.

`size=` sets the length of the shorter side. The default is 800 with the longer side at most 1333, or 320 with at most 640 for `fasterrcnn-mobilenet-320`. The limit on the longer side changes in proportion, so `size=600` limits it to about 1000.

The two MobileNet files look the same inside. If you load one by its path alone, ODII goes by the training arguments saved in the file or by the file name, and otherwise assumes `fasterrcnn-mobilenet`. Pass the model name to be sure.

To load a model you fine-tuned, see [torchvision Faster R-CNN files](trained-models.md#torchvision-faster-r-cnn-files).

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

To load a model you trained, see [Use your trained model](trained-models.md).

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

A detector from another library needs a postprocessor that turns its output into `Detections`. This one wraps RetinaNet, which isn't built in:

```python
import odii
from odii import Detections, Pipeline
from odii.pre import Letterbox
from odii.stages import Postprocessor
from torchvision.models import detection

WEIGHTS = detection.RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT


class RetinaNetPost(Postprocessor):
    def __call__(self, raw, meta, conf, iou):
        out = raw[0]                                      # torchvision already applied NMS
        keep = out["scores"] >= conf
        boxes = out["boxes"][keep].cpu().numpy()
        boxes = (boxes - [*meta.pad, *meta.pad]) / meta.ratio[0]   # back to original pixels
        return Detections(boxes, out["scores"][keep].cpu().numpy(), out["labels"][keep].cpu().numpy())


model = detection.retinanet_resnet50_fpn_v2(weights=WEIGHTS)
det = Pipeline(Letterbox(800), model, RetinaNetPost(), class_names=WEIGHTS.meta["categories"])
dets = det("tests/images/test_image.jpg")
tiled = odii.tiled(det)
```

`class_names` gives the labels their names. torchvision's list has one entry for each label number that the model returns.

You can also skip `Pipeline`. Tiling, TTA, ensembles, streaming, and `odii.diff` accept any callable that takes an image or a list of images, plus `conf` and `iou`, and returns `Detections`.
