# Object Detection Inference Interface (ODII)

One small API for running YOLOX, YOLOv3, YOLOv4, YOLOv6 and YOLOv7 (and your own PyTorch detectors)
on images. Models are built from three swappable stages: **preprocess → model → postprocess**.

```python
import odii

det = odii.load("yolov7", weights="weights/yolov7.pt")        # device="auto": cuda → mps → cpu
dets = det("street.jpg", conf=0.5, iou=0.45)                   # path | BGR ndarray | PIL image

dets.xyxy         # (N, 4) float32, original-image pixels
dets.scores       # (N,)   float32
dets.class_ids    # (N,)   int
dets.labels()     # class names
dets[dets.scores > 0.8]; len(dets); dets.to_dict()
dets.save(image, "out.jpg")                                    # or dets.plot(image) -> ndarray
```

## Install

Install the PyTorch build you need first (<https://pytorch.org/get-started/locally/>), then:

```bash
pip install odii            # Python >= 3.10, torch >= 2.1
pip install "odii[supervision]"   # optional: Detections.to_supervision()
```

Weights are **not** bundled: download the COCO checkpoint you want (links below, or `odii models`)
and pass `weights=`. The Darknet `.cfg` files and YOLOX experiment files for the COCO models are
bundled.

## Models

| Name | Weights | Input | Boxes | NMS | Get weights | License |
|---|---|---|---|---|---|---|
| `yolox-s/m/l/x` (`yolox_s`…) | `.pth` | 640 | float | class-agnostic | [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX#benchmark) | Apache-2.0 |
| `yolov3` | `.weights` | 416 | int | per class | [yolov3.weights](https://pjreddie.com/media/files/yolov3.weights) | GPL-3.0 |
| `yolov4` | `.weights` | cfg (608) | int | per class | [Darknet](https://github.com/AlexeyAB/darknet#pre-trained-models) | Apache-2.0 |
| `yolov6`, `yolov6-n/s/m/l` | `.pt` | 640 | int | per class | [YOLOv6](https://github.com/meituan/YOLOv6#benchmark) | GPL-3.0 |
| `yolov7` | `.pt` | 640 | int | class-agnostic | [YOLOv7](https://github.com/WongKinYiu/yolov7#performance) | GPL-3.0 |

Each model keeps its upstream pre/post-processing exactly (results match the 0.1 implementation;
see *Testing*). Defaults are `conf=0.5, iou=0.45` for every model.

**Devices** (`odii models` prints this): all five models are verified on **CPU** and **Apple Silicon
(MPS)**; CUDA is untested. MPS can differ from CPU by a pixel or so and ~1e-3 in score.

See [examples/usage_examples.ipynb](examples/usage_examples.ipynb) for a runnable tour of the API
(inputs, `Detections`, thresholds, devices, all models, custom names, stage swapping, custom models, CLI, migration).

## CLI

```bash
odii models
odii predict yolov7 street.jpg --weights weights/yolov7.pt --conf 0.5 --save out.jpg [--json]
```

## Custom models

* Custom-trained YOLOv6/YOLOv7: pass `class_names=[...]` or `"my.names"`; the count is validated
  against the checkpoint. Without names you get `class_0…` and a warning.
* YOLOv3/YOLOv4: `config="my.cfg"`. YOLOX: `exp="my_exp.py"`.
* Your own `nn.Module`, mixing stages, registering models and shipping add-ons via entry points:
  see [docs/custom-models.md](docs/custom-models.md).

## Migrating from 0.1

`odii.INFERENCE`, `plot_results`, `load_classes` and `load_yaml` still work but emit
`DeprecationWarning` and will be removed. They return the same results as before, and each old
`infer_<model>` method keeps its old default thresholds (`infer_yolox`/`infer_yolov3` 0.25/0.45,
`infer_yolov4`/`infer_yolov6`/`infer_yolov7` 0.5/0.2; `infer_image` 0.5/0.45). **The new API uses
0.5/0.45 for every model.** Other changes: Python ≥ 3.10; training-only dependencies are gone;
`plot_results` needs `pip install odii[plot]`; `visualize_predictions` now uses the class names you
passed (it previously crashed).

## Security note

PyTorch checkpoints are pickles: loading one executes code. ODII loads YOLOv6/YOLOv7 checkpoints
with `weights_only=False` (required for full-model pickles), so **only load weights you trust**.

## Testing

```bash
pip install -e ".[dev]"
pytest                                   # fast tests, no weights
ODII_WEIGHTS_DIR=~/weights pytest        # + parity tests against tests/baselines/*.json
```

Baselines were captured on CPU from the 0.1 code (`scripts/capture_baselines.py`, torch 2.2.2,
OpenCV 4.9). Parity tests skip when your OpenCV major.minor differs, because `cv2.resize` output
differs between versions.

## License & acknowledgements

GPL-3.0 (see `LICENSE`). Vendored inference code keeps its upstream license files under
`src/odii/_vendor/*/`:
[YOLOX](https://github.com/Megvii-BaseDetection/YOLOX),
[PyTorch-YOLOv3](https://github.com/eriklindernoren/PyTorch-YOLOv3),
[pytorch-YOLOv4](https://github.com/Tianxiaomo/pytorch-YOLOv4),
[YOLOv6](https://github.com/meituan/YOLOv6),
[YOLOv7](https://github.com/WongKinYiu/yolov7).
