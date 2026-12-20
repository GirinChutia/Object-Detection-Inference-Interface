<p align="center">
  <img src="assets/banner.svg" alt="ODII: Object Detection Inference Interface" width="100%">
</p>

ODII runs YOLOX, YOLOv3, YOLOv4, YOLOv6 and YOLOv7 through one API. Each model keeps the
pre- and post-processing of its original repository, so results match those projects. A model is
three small stages, which you can swap or reuse for your own PyTorch detector.

<p align="center">
  <img src="assets/demo.jpg" alt="YOLOv7 detections on a test photo: car, person, dog, suitcase" width="62%">
</p>

```python
import cv2
import odii

det = odii.load("yolov7", weights="weights/yolov7.pt")   # device="auto": CUDA, then MPS, then CPU
image = cv2.imread("tests/images/test_image.jpg")
dets = det(image)                                         # also accepts a path or a PIL image

print(dets.labels())     # ['car', 'dog', 'suitcase', 'person']
print(dets.xyxy)         # float32 (N, 4), pixel coordinates in the original image
dets.save(image, "out.jpg")
```

## Install

Install the PyTorch build that fits your machine first (see
[pytorch.org](https://pytorch.org/get-started/locally/)), then:

```bash
pip install odii
```

Needs Python 3.10 or newer and torch 2.1 or newer. Optional extras: `odii[supervision]` for
`Detections.to_supervision()` and `odii[plot]` for the deprecated `plot_results`.

ODII does not download weights. Get the COCO checkpoint for the model you want from the links
below and pass its path as `weights=`. The Darknet `.cfg` files and the YOLOX experiment files for
the COCO models ship with the package.

## Models

| Name | Weights | Input | Boxes | NMS | Where to get weights | License |
|---|---|---|---|---|---|---|
| `yolox-s` `-m` `-l` `-x` | `.pth` | 640 | float | class-agnostic | [YOLOX releases](https://github.com/Megvii-BaseDetection/YOLOX#benchmark) | Apache-2.0 |
| `yolov3` | `.weights` | 416 | int | per class | [yolov3.weights](https://pjreddie.com/media/files/yolov3.weights) | GPL-3.0 |
| `yolov4` | `.weights` | 608 (from cfg) | int | per class | [Darknet](https://github.com/AlexeyAB/darknet#pre-trained-models) | Apache-2.0 |
| `yolov6` `-n` `-s` `-m` `-l` | `.pt` | 640 | int | per class | [YOLOv6 releases](https://github.com/meituan/YOLOv6#benchmark) | GPL-3.0 |
| `yolov7` | `.pt` | 640 | int | class-agnostic | [YOLOv7 releases](https://github.com/WongKinYiu/yolov7#performance) | GPL-3.0 |

The old names (`yolox_s`, `yolov6s`, ...) still work. `odii models` prints this table from the
registry.

"Boxes" says how each upstream project rounds coordinates; ODII keeps that behaviour, and the
values are returned as float32 either way. The default thresholds are `conf=0.5, iou=0.45` for
every model.

**Devices.** All five models are tested on CPU and on Apple Silicon (MPS). CUDA is supported in
the sense that any torch device string is accepted and the CUDA-only calls were removed from the
inference path, but it has not been tested. MPS results can differ from CPU by about a pixel and
1e-3 in score.

## How it works

<p align="center">
  <img src="assets/pipeline.svg" alt="image, Preprocessor, ModelStage, Postprocessor, Detections; PreprocessMeta passes from the preprocessor to the postprocessor" width="100%">
</p>

The preprocessor records what it did to the image (original size, scale, padding) in a
`PreprocessMeta`; the postprocessor uses it to put boxes back in original-image pixels. Stages
carry a format tag such as `yolo_xywh_obj_cls`. `Pipeline` checks tags when you build it or swap
a stage. A mismatch raises a `ValueError` that names both sides, for example
"`_V7Stage` produces `yolo_xywh_obj_cls` but `NeedsDarknet` expects `darknet_boxes_confs`", and
the pipeline keeps its previous stage. Swapping a compatible stage just works:

```python
from odii.models.yolov7 import Yolov7Preprocessor

det.pre = Yolov7Preprocessor(size=1280)
```

## Working with results

```python
dets.xyxy                       # (N, 4) float32
dets.scores                     # (N,)   float32
dets.class_ids                  # (N,)   int
dets.labels()                   # class names

dets[dets.scores > 0.8]         # boolean mask, slicing
len(dets)
dets.to_dict()                  # plain lists, JSON-serialisable
dets.plot(image)                # copy of a BGR image with boxes drawn
```

Several inputs at once return a list: `det([path_a, array_b, pil_c])`.

## Command line

```bash
odii models
odii predict yolov7 street.jpg --weights weights/yolov7.pt --conf 0.5 --save out.jpg
odii predict yolov7 street.jpg --weights weights/yolov7.pt --json
```

`examples/usage_examples.ipynb` walks through all of this with runnable cells.

## Your own models

**Custom-trained YOLO checkpoints.** For YOLOv6 and YOLOv7 pass `class_names=` (a list or a
`.names` file); the length is checked against the checkpoint. YOLOv3 and YOLOv4 take
`config="my.cfg"`, YOLOX takes `exp="my_exp.py"`. Without names on a non-COCO model you get
`class_0`, `class_1`, ... and a warning.

**Any PyTorch detector.** Wrap an `nn.Module` in a `Pipeline`, reuse the built-in stages or write
your own, register it with `odii.register`, and optionally ship it as a package through the
`odii.models` entry point. [docs/custom-models.md](docs/custom-models.md) has a complete example,
and the code in it is run by the test suite.

## Coming from 0.1

The 0.1 API (`INFERENCE`, `plot_results`, `load_classes`, `load_yaml`) still works, prints a
`DeprecationWarning`, and returns the same results as before. Things that changed:

* The new API uses `conf=0.5, iou=0.45` for every model. The old `infer_<model>` methods keep
  their own defaults (`infer_yolox` and `infer_yolov3` 0.25/0.45; `infer_yolov4`, `infer_yolov6`,
  `infer_yolov7` 0.5/0.2), and `infer_image` still passes 0.5/0.45.
* Python 3.10 or newer. The training-only dependencies (pycocotools, imgaug, pandas, seaborn) are gone.
* `plot_results` needs `pip install odii[plot]`.
* `visualize_predictions` used an attribute that did not exist; it now uses the class names you passed.

## Checkpoints are pickles

Loading a PyTorch checkpoint runs code stored in the file. YOLOv6 and YOLOv7 checkpoints are
whole-model pickles, so ODII loads them with `weights_only=False`. Only load files from sources
you trust.

## Development

```bash
pip install -e ".[dev]"
pytest                                    # fast tests, no weights needed
ODII_WEIGHTS_DIR=~/weights pytest         # adds parity tests against tests/baselines
```

The baselines in `tests/baselines/*.json` are the 0.1 implementation's CPU output
(`scripts/capture_baselines.py`; torch 2.2.2, OpenCV 4.9) for three images at two thresholds. Parity tests are skipped if your
OpenCV minor version differs from the one in the baseline, because `cv2.resize` output changes
between versions.

## License

GPL-3.0, see [LICENSE](LICENSE). The inference code of the original projects is vendored under
`src/odii/_vendor/`, each with its own license file:
[YOLOX](https://github.com/Megvii-BaseDetection/YOLOX),
[PyTorch-YOLOv3](https://github.com/eriklindernoren/PyTorch-YOLOv3),
[pytorch-YOLOv4](https://github.com/Tianxiaomo/pytorch-YOLOv4),
[YOLOv6](https://github.com/meituan/YOLOv6) and
[YOLOv7](https://github.com/WongKinYiu/yolov7).
