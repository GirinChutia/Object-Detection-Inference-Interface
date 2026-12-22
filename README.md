<p align="center">
  <img src="assets/banner.svg" alt="ODII: Object Detection Inference Interface" width="100%">
</p>

<p align="center">
  <a href="https://github.com/GirinChutia/Object-Detection-Inference-Interface/actions/workflows/ci.yml"><img src="https://github.com/GirinChutia/Object-Detection-Inference-Interface/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-blue" alt="License GPL-3.0"></a>
</p>

<p align="center">
  Run any object detector in Python, whether it's your own PyTorch or ONNX model or one of the built-in RF-DETR, D-FINE, and YOLO models.<br>
  ODII adds tiling, test-time augmentation, video streaming, object tracking, and an HTTP server on top.
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> &nbsp;&middot;&nbsp;
  <a href="#what-you-can-do">What you can do</a> &nbsp;&middot;&nbsp;
  <a href="#built-in-models">Models</a> &nbsp;&middot;&nbsp;
  <a href="#learn-more">Guides and notebooks</a>
</p>

---

## Quickstart

ODII needs Python 3.10 or later. Install it, then download the weights for a small model (72 MB):

```bash
pip install "odii[torch] @ git+https://github.com/GirinChutia/Object-Detection-Inference-Interface.git"
curl -LO https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth
```

Run it on one of your own photos:

```python
import cv2
import odii

det = odii.load("yolox-s", weights="yolox_s.pth")   # picks CUDA, then MPS, then CPU
image = cv2.imread("photo.jpg")
dets = det(image)

print(dets.labels())            # for example ['person', 'car', 'dog']
print(dets.xyxy)                # boxes in the pixels of your photo
dets.save(image, "out.jpg")     # your photo with the boxes drawn
```

<details>
<summary>Other ways to install</summary>

<br>

To pick a specific CUDA or CPU build of PyTorch, install it from [pytorch.org](https://pytorch.org/get-started/locally/) first.

To work from a clone, run `pip install -e ".[torch]"` in the repository folder.

Replace `torch` with another extra, or combine them, as in `odii[torch,export]`:

| Extra | Use it to |
| :--- | :--- |
| `torch` | Run PyTorch models |
| `detr` | Run RF-DETR and D-FINE (needs PyTorch 2.6 or newer) |
| `onnx` | Run ONNX models without PyTorch |
| `export` | Export models with `odii export` |
| `supervision` | Convert results with `Detections.to_supervision()` |
| `plot` | Call the deprecated `plot_results` |
| `eval` | Measure accuracy with `odii.evaluate` or `odii eval` |

</details>

## What you can do

**Find small objects.** Tiling runs the detector on overlapping pieces of a large image and merges the results.

<p align="center">
  <img src="assets/tiling.jpg" alt="Part of a photo of Shibuya Crossing, shown twice. One pass finds 0 objects. With tiling, boxes appear around people and vehicles, 79 in the whole photo." width="100%">
  <br><sub>YOLOX-s, 416-pixel tiles, <code>conf=0.25</code>. Counts are for the whole photo, cropped here. Photo: David Kernan, <a href="examples/images/SOURCES.md">CC BY 4.0</a></sub>
</p>

**Get a second opinion.** Test-time augmentation (TTA) runs the same photo several times, for example as it is, mirrored, and enlarged. ODII merges the results into one set of boxes and reports how much the passes disagreed about each one.

```python
tta = odii.tta(det, flips=("h",), scales=(1.0, 1.5))   # 4 passes: 2 sizes, each also mirrored
dets = tta(image)
dets.disagreement                                      # one value per box: 0 means the passes agree
```

More passes take more time. [How TTA works](docs/features.md#test-time-augmentation) lists the options and their cost.

**Track objects.** ODII gives each object in a video an ID and keeps it from frame to frame.

```python
for frame in odii.track(det, "clip.mp4"):
    print(frame.detections.track_ids, frame.detections.labels())
```

[How tracking works](docs/features.md#tracking) covers the three trackers and their limits.

Wrap or extend any detector in a line or two:

| To do this | Write this | See it run |
| :--- | :--- | :--- |
| Tile large images | `odii.tiled(det)` | [Notebook 3](examples/03_small_and_hard_objects.ipynb) |
| Merge flipped and rescaled passes (TTA) | `odii.tta(det)` | [Notebook 3](examples/03_small_and_hard_objects.ipynb) |
| Combine several models | `odii.ensemble([det_a, det_b])` | [Notebook 3](examples/03_small_and_hard_objects.ipynb) |
| Reject blurred or dark frames | `quality_gate=InputQualityGate(...)` | [Notebook 4](examples/04_pipeline_controls.ipynb) |
| Keep only what's inside a zone | `post_filters=[ZoneFilter([...])]` | [Notebook 4](examples/04_pipeline_controls.ipynb) |
| Read video, folders, or cameras | `det.stream("clip.mp4")` | [Notebook 5](examples/05_video_and_streams.ipynb) |
| Track objects in video | `odii.track(det, "clip.mp4")` | [Notebook 8](examples/08_object_tracking.ipynb) |
| Run without PyTorch | `odii.export(det, "bundle/")` | [Notebook 6](examples/06_deploy_onnx_and_serve.ipynb) |
| Serve over HTTP | `odii serve bundle/` | [Notebook 6](examples/06_deploy_onnx_and_serve.ipynb) |
| Measure accuracy (mAP) on labelled images | `odii.evaluate(det, "data.yaml")` | [Evaluation guide](docs/evaluation.md) |
| Compare two models | `odii.diff(det_a, det_b, images)` | [Notebook 7](examples/07_compare_and_monitor.ipynb) |
| Try a new model on live traffic | `odii.shadow(det_a, det_b, "logs/")` | [Notebook 7](examples/07_compare_and_monitor.ipynb) |

## How it works

<p align="center">
  <img src="assets/pipeline.svg" alt="Images, video, or streams go through preprocess, model, and postprocess steps and come out as detections. Tiling, TTA, and ensembles are optional. ONNX export, an HTTP server, model comparison, testing on live traffic, and benchmarking are also included." width="100%">
</p>

Every detector has three steps, and you can replace any of them.

## Use your own detector

Give ODII your model and a small class that turns its output into `Detections`. Tiling, TTA, ensembles, filters, streaming, and tracking then work with it.

```python
from odii import Pipeline
from odii.pre import Letterbox

det = Pipeline(Letterbox(640), my_model, MyPostprocessor(), class_names=["cat", "dog"])
```

`my_model` can be any PyTorch module, or an ONNX file through `OnnxStage("model.onnx")`. The [custom models guide](docs/custom-models.md) shows how to write the postprocessor, and [notebook 2](examples/02_models.ipynb) adds Faster R-CNN from torchvision.

## Built-in models

<p align="center">
  <img src="assets/models-compare.gif" alt="Built-in YOLO models (YOLOv7, YOLOX-s, YOLOv6-s, YOLOv4, YOLOv3) running on test_image.jpg at conf=0.5, iou=0.45" width="70%">
</p>

| Name | Weights | License |
| :--- | :--- | :--- |
| `rfdetr-n` `-s` `-m` `-l` | [Hugging Face](https://huggingface.co/Roboflow) or `.pth` | Apache-2.0 |
| `dfine-n` `-s` `-m` `-l` `-x` | [Hugging Face](https://huggingface.co/ustc-community) or [`.pth`](https://github.com/Peterande/D-FINE#model-zoo) | Apache-2.0 |
| `yolox-s` `-m` `-l` `-x` | [`.pth` files](https://github.com/Megvii-BaseDetection/YOLOX#benchmark) | Apache-2.0 |
| `yolov3` | [`yolov3.weights`](https://pjreddie.com/media/files/yolov3.weights) | GPL-3.0 |
| `yolov4` | [`.weights` files](https://github.com/AlexeyAB/darknet#pre-trained-models) | Apache-2.0 |
| `yolov6` `-n` `-s` `-m` `-l` | [`.pt` files](https://github.com/meituan/YOLOv6#benchmark) | GPL-3.0 |
| `yolov7` | [`.pt` files](https://github.com/WongKinYiu/yolov7#performance) | GPL-3.0 |

RF-DETR and D-FINE were the most accurate in our tests. They need the `detr` extra, and ODII downloads their weights when you pass a Hugging Face ID:

```python
det = odii.load("rfdetr-s", weights="Roboflow/rf-detr-small")
```

On 500 COCO photos, `rfdetr-s` scored 55.3 AP, `dfine-s` 50.5, `yolov6-s` 46.4, and `yolox-s` 42.5. The [models guide](docs/models.md#rf-detr-and-d-fine) has the details.

The built-in models are tested on CPU and Apple silicon (MPS). CUDA is untested. You can load your own trained weights too: see the [built-in models guide](docs/models.md).

> [!WARNING]
> ODII loads checkpoints in PyTorch's safe mode. YOLOv6 and YOLOv7 files are pickled models, so they need `trust=True` (or `--trust` on the command line). Trusting a file lets it run code, so only do this for files whose source you trust. Use a recent PyTorch too, because safe mode itself has had security fixes.

## Learn more

| Guide | Covers |
| :--- | :--- |
| [Features](docs/features.md) | Results, hooks, filters, tiling, TTA, ensembles, video, and tracking |
| [Built-in models](docs/models.md) | RF-DETR and D-FINE, input sizes, custom checkpoints, and swapping steps |
| [Custom models](docs/custom-models.md) | Bringing your own network |
| [Deployment](docs/deployment.md) | ONNX, the HTTP server, comparing models, and the command line |
| [Evaluation](docs/evaluation.md) | Accuracy (mAP) on labelled images, comparing two models, and checking TTA and tiling |

The eight [example notebooks](examples/README.md) have their outputs saved, so you can read them on GitHub. Start with the [quickstart](examples/01_quickstart.ipynb).

## Development

```bash
pip install -e ".[dev]"
pytest                                    # fast tests, no weights needed
ODII_WEIGHTS_DIR=~/weights pytest         # adds parity tests
python scripts/run_notebooks.py           # runs the example notebooks (needs weights)
```

The [test notes](tests/README.md) explain the parity baselines.

## License

ODII is licensed under [GPL-3.0](LICENSE). It includes inference code from five projects, each with its own license file.

<details>
<summary>Included projects</summary>

<br>

| Project | Vendored path | License |
| :--- | :--- | :--- |
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | `src/odii/_vendor/yolox` | Apache-2.0 |
| [PyTorch-YOLOv3](https://github.com/eriklindernoren/PyTorch-YOLOv3) | `src/odii/_vendor/yolov3` | GPL-3.0 |
| [pytorch-YOLOv4](https://github.com/Tianxiaomo/pytorch-YOLOv4) | `src/odii/_vendor/yolov4` | Apache-2.0 |
| [YOLOv6](https://github.com/meituan/YOLOv6) | `src/odii/_vendor/yolov6` | GPL-3.0 |
| [YOLOv7](https://github.com/WongKinYiu/yolov7) | `src/odii/_vendor/yolov7` | GPL-3.0 |

</details>
