<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img src="assets/hero-light.svg" alt="ODII: Object Detection Inference Interface. Six optical inspection tiles with labeled detection boxes: apples on a branch, parcels on a conveyor, reef fish, microscopy cells, machined hex nuts with a cracked nut alert, and a car." width="100%">
  </picture>
</p>

<h3 align="center">Run, track, test, and deploy any object detector from one Python object.</h3>

<p align="center">
  <a href="https://github.com/GirinChutia/Object-Detection-Inference-Interface/actions/workflows/ci.yml"><img src="https://github.com/GirinChutia/Object-Detection-Inference-Interface/actions/workflows/ci.yml/badge.svg?style=flat-square" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-32363b?style=flat-square&logo=python&logoColor=fa6d38&labelColor=171a1e" alt="Python 3.10+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-fa6d38?style=flat-square&labelColor=171a1e" alt="License Apache-2.0"></a>
</p>

```python
import odii

det = odii.load("rfdetr-s", weights="Roboflow/rf-detr-small")

det("photo.jpg")                    # find objects
odii.tiled(det)("aerial.jpg")       # find small objects in a large image
odii.track(det, "sleigh.mp4")       # follow each object through a video
odii.evaluate(det, "data.yaml")     # measure accuracy on your own images
odii.export(det, "bundle/")         # run it without PyTorch
```

The built-in models know 80 everyday objects, such as people, animals, vehicles, and food. For other subjects, such as cells or machined parts, load weights you trained or [bring your own model](#use-your-own-model).

<table>
  <tr>
    <td align="center" valign="top" width="20%"><a href="#find-small-objects"><img src="assets/icons/tiles.svg" width="36" alt=""><br><b>Find</b></a><br><sub>small objects in large images</sub></td>
    <td align="center" valign="top" width="20%"><a href="#track-anything"><img src="assets/icons/track.svg" width="36" alt=""><br><b>Track</b></a><br><sub>anything through a video</sub></td>
    <td align="center" valign="top" width="20%"><a href="#know-whether-a-change-helped"><img src="assets/icons/measure.svg" width="36" alt=""><br><b>Measure</b></a><br><sub>whether a change helped</sub></td>
    <td align="center" valign="top" width="20%"><a href="#deploy-without-pytorch"><img src="assets/icons/deploy.svg" width="36" alt=""><br><b>Deploy</b></a><br><sub>without PyTorch</sub></td>
    <td align="center" valign="top" width="20%"><a href="#use-your-own-model"><img src="assets/icons/plug.svg" width="36" alt=""><br><b>Plug in</b></a><br><sub>your own model</sub></td>
  </tr>
</table>

<p align="center"><sub>Also includes <a href="#odii-studio">ODII Studio</a>, a local browser workbench for inspecting, diffing, tracking, and exporting models.</sub></p>

## Quickstart

You need Python 3.10 or later.

```bash
pip install "odii[detr] @ git+https://github.com/GirinChutia/Object-Detection-Inference-Interface.git"
```

Run it on one of your photos. The first run downloads the weights (129 MB).

```python
import cv2
import odii

det = odii.load("rfdetr-s", weights="Roboflow/rf-detr-small")
image = cv2.imread("photo.jpg")
dets = det(image)

print(dets.labels())            # for example ['person', 'car', 'dog', 'suitcase']
print(dets.xyxy)                # boxes, in pixels of your photo
dets.save(image, "out.jpg")     # your photo with the boxes drawn
```

ODII runs on CUDA if it's available, then Apple silicon (MPS), then the CPU. We haven't tested CUDA yet.

<details>
<summary>Other ways to install</summary>

<br>

To pick a specific CUDA or CPU build of PyTorch, install it from [pytorch.org](https://pytorch.org/get-started/locally/) first.

To work from a clone, run `pip install -e ".[detr]"` in the repository folder.

Replace `detr` with another extra, or combine them, as in `odii[detr,export]`:

| Extra | Use it to |
| :--- | :--- |
| `detr` | Run RF-DETR and D-FINE (includes `torch`, needs PyTorch 2.6 or later) |
| `torch` | Run YOLO and your own PyTorch models |
| `onnx` | Run ONNX models without PyTorch |
| `export` | Export models with `odii export` |
| `eval` | Measure accuracy with `odii.evaluate` or `odii eval` |
| `supervision` | Convert results with `Detections.to_supervision()` |
| `plot` | Call the deprecated `plot_results` |

</details>

## Find small objects

A detector shrinks a large photo to its input size, and small objects disappear. Tiling runs the detector on overlapping pieces at closer to full size, then merges the results.

```python
dets = odii.tiled(det, tile_size=416)(image)
```

<p align="center">
  <img src="assets/small-objects.webp" alt="The same view of Shibuya Crossing twice. One pass gives 2 detections. Tiling gives 91, with boxes around people and vehicles." width="100%">
  <br><sub>RF-DETR small, <code>conf=0.25</code>. Yellow boxes are people, blue are vehicles, white is anything else. Photo: David Kernan, <a href="examples/images/SOURCES.md">CC BY 4.0</a></sub>
</p>

[Tiling options](docs/features.md#tiling-test-time-augmentation-and-ensembles) &nbsp;&middot;&nbsp; [Notebook 3](examples/03_small_and_hard_objects.ipynb)

## Track anything

Each object gets a number that follows it from frame to frame. Tracking works on any class your model detects.

```python
for frame in odii.track(det, "sleigh.mp4"):
    print(frame.detections.track_ids, frame.detections.labels())
```

<p align="center">
  <img src="assets/sleigh-tracking.webp" alt="Clip of a horse-drawn sleigh passing a herd of elk in the snow. The horses keep the number 8 as they cross the picture, and the driver, passengers, and elk have their own boxes." width="100%">
  <br><sub>The horses stay number 8 as they pass behind the elk. Video: <a href="https://commons.wikimedia.org/wiki/File:Sleigh_Rides_on_the_National_Elk_Refuge.webm">USFWS Mountain-Prairie</a> (public domain)</sub>
</p>

The model has no elk label, so it calls an elk a cow in one frame and a horse in the next. For this clip, we used `class_groups` to let those labels share a number:

```python
odii.track(det, "sleigh.mp4", class_groups=[["horse", "cow", "sheep", "dog", "bear", "elephant"]])
```

If the camera moves, add `tracker="botsort"`. Trackers compare positions and ignore appearance, so numbers can swap when objects cross.

[Tracking guide](docs/features.md#tracking) &nbsp;&middot;&nbsp; [Beginner's notebook](examples/08_object_tracking.ipynb)

## Know whether a change helped

Score two detectors on your labeled images. ODII puts a 95% interval on the difference, so you can tell a real gain from noise.

```python
old = odii.evaluate(det, "data.yaml")
new = odii.evaluate(odii.tta(det), "data.yaml")
print(new.compare(old).to_markdown())
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/compare.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/compare-light.svg">
    <img src="assets/compare-light.svg" alt="Change in AP for YOLOX-s on Pascal VOC. A mirrored pass changed AP by +1.7, with a 95% interval from +1.5 to +1.9: a clear gain. 416-pixel tiles changed AP by -0.7, with an interval from -1.0 to -0.5: a clear loss." width="100%">
  </picture>
</p>

VOC photos are small and mostly show large objects. Tiling is meant for large images with small objects, so test it on your own data.

To measure several models at once, with speed and your device details in one table, use the command line. `voc2007` downloads a public test set, or you can pass your own images:

```bash
odii compare voc2007 yolox-s=yolox_s.pth rfdetr-s --export
```

Without labels, `odii.diff` shows where two models disagree, and `odii.shadow` tries a new model on live traffic while the old one keeps answering. Evaluation needs the `eval` extra.

[Evaluation guide](docs/evaluation.md) &nbsp;&middot;&nbsp; [Notebook 7](examples/07_compare_and_monitor.ipynb)

## Deploy without PyTorch

Export to ONNX and start an HTTP server. ODII compares the exported model with the original and doesn't write the bundle if the results differ.

```bash
odii export rfdetr-s --weights Roboflow/rf-detr-small --out bundle/ --verify-image photo.jpg
odii serve bundle/ --port 8080
curl --data-binary @photo.jpg http://127.0.0.1:8080/predict
```

Exporting needs the `export` extra. The machine that serves the model needs only `onnx`.

### What export changes

Export writes ONNX and works for all 20 built-in models. On the full VOC2007 test set, the exported FP32 models stayed within 0.1 AP of PyTorch.

Speed depends on your hardware, so we don't publish times. To time models on your own machine, before and after export, run:

```bash
odii compare voc2007 yolox-s=yolox_s.pth rfdetr-s --export --limit 100
```

Close other apps first, and keep a laptop plugged in. `--half` halves the file size, but the model can run slower. D-FINE and RF-DETR large don't support it.

[Deployment guide](docs/deployment.md) &nbsp;&middot;&nbsp; [Notebook 6](examples/06_deploy_onnx_and_serve.ipynb)

## ODII Studio

<p align="center">
  <img src="assets/studio-inspect.png" alt="ODII Studio Inspect workspace showing live object detections, confidence histogram, and detection table" width="100%">
  <br><sub>Inspect, compare, track, benchmark, and export detectors locally with <code>odii ui</code>.</sub>
</p>

Start the local browser workbench to inspect detections, compare two runs, track video, profile latency, and export ONNX bundles:

```bash
odii ui
```

Pass a model name, ONNX file, or exported bundle to load it on startup:

```bash
odii ui rfdetr-s
odii ui yolox-s --weights weights/yolox_s.pth
odii ui bundle/ --port 7860 --no-open
```

The server binds to `127.0.0.1:7860` by default and needs no extra Python packages beyond the runtime for the model you load. Inside the browser you can scrub confidence thresholds on cached detections, draw ROI crops and zone polygons, turn on tiling or TTA, compare two configurations with a split curtain, stream video or webcam tracking, run `odii bench`, export ONNX bundles, and copy matching Python or CLI commands.

## Built-in models

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/accuracy.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/accuracy-light.svg">
    <img src="assets/accuracy-light.svg" alt="AP on Pascal VOC 2007 test: RF-DETR large 76.8, RF-DETR medium 76.5, RF-DETR small 75.9, D-FINE xlarge 75.8, D-FINE large 74.5, RF-DETR nano 74.2, YOLOv9-c 73.0, D-FINE medium 72.7, YOLOv9-m 72.0, YOLOX-x 71.9, YOLOv7 70.7, YOLOX-l 70.5, D-FINE small 69.9, YOLOv9-s 69.1, YOLOX-m 67.9, D-FINE nano 66.7, YOLOv9-t 62.8, YOLOv4 62.6, YOLOX-s 60.7, YOLOv3 53.1." width="100%">
  </picture>
</p>

<details>
<summary>AP, AP50, and AP after export for all 20 models</summary>

| Model | AP | AP50 | AP after export |
| :--- | ---: | ---: | ---: |
| RF-DETR large | 76.8 | 93.2 | 76.8 |
| RF-DETR medium | 76.5 | 93.1 | 76.5 |
| RF-DETR small | 75.9 | 92.8 | 75.9 |
| D-FINE xlarge | 75.8 | 92.6 | 75.8 |
| D-FINE large | 74.5 | 91.8 | 74.5 |
| RF-DETR nano | 74.2 | 91.9 | 74.2 |
| YOLOv9-c | 73.0 | 90.4 | 73.0 |
| D-FINE medium | 72.7 | 90.4 | 72.7 |
| YOLOv9-m | 72.0 | 89.8 | 72.0 |
| YOLOX-x | 71.9 | 90.3 | 71.9 |
| YOLOv7 | 70.7 | 89.9 | 70.7 |
| YOLOX-l | 70.5 | 89.3 | 70.6 |
| D-FINE small | 69.9 | 88.3 | 69.9 |
| YOLOv9-s | 69.1 | 87.2 | 69.1 |
| YOLOX-m | 67.9 | 88.3 | 67.9 |
| D-FINE nano | 66.7 | 86.4 | 66.7 |
| YOLOv9-t | 62.8 | 82.3 | 62.8 |
| YOLOv4 | 62.6 | 87.0 | 62.6 |
| YOLOX-s | 60.7 | 84.4 | 60.7 |
| YOLOv3 | 53.1 | 82.5 | 53.1 |

</details>

We ran PyTorch on the GPU of an Apple M5, and the exported FP32 models with CoreML on the same Mac. AP is the COCO average over IoU 0.50 to 0.95. The models were trained on COCO and tested on the 20 VOC classes without retraining, so don't compare these scores with published COCO or VOC results. The [models guide](docs/models.md#accuracy) has the device details and scores by object size.

| Model | Names | Weights | Weights license |
| :--- | :--- | :--- | :--- |
| RF-DETR | `rfdetr-n` `-s` `-m` `-l` | [Hugging Face](https://huggingface.co/Roboflow) or `.pth` | See [roboflow/rf-detr](https://github.com/roboflow/rf-detr) |
| D-FINE | `dfine-n` `-s` `-m` `-l` `-x` | [Hugging Face](https://huggingface.co/ustc-community) or [`.pth`](https://github.com/Peterande/D-FINE#model-zoo) | See [Peterande/D-FINE](https://github.com/Peterande/D-FINE) |
| YOLOX | `yolox-s` `-m` `-l` `-x` | [`.pth`](https://github.com/Megvii-BaseDetection/YOLOX#benchmark) | See [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) |
| YOLOv9 | `yolov9-t` `-s` `-m` `-c` | [`.pt`](https://github.com/MultimediaTechLab/YOLO/releases/tag/v1.0-alpha) | See [WongKinYiu/yolov9](https://github.com/WongKinYiu/yolov9) |
| YOLOv7 | `yolov7` | [`v7.pt`](https://github.com/MultimediaTechLab/YOLO/releases/tag/v1.0-alpha) | See [WongKinYiu/yolov7](https://github.com/WongKinYiu/yolov7) |
| YOLOv4 | `yolov4` | [`.weights`](https://github.com/AlexeyAB/darknet#pre-trained-models) | See [AlexeyAB/darknet](https://github.com/AlexeyAB/darknet) |
| YOLOv3 | `yolov3` | [`.weights`](https://pjreddie.com/media/files/yolov3.weights) | See [pjreddie/darknet](https://github.com/pjreddie/darknet) |

ODII downloads weights only from Hugging Face. For the YOLO models, download the file and pass its path as `weights`. The [models guide](docs/models.md) also covers weights you trained yourself.

ODII loads checkpoints in PyTorch's safe mode. It refuses a file that needs to run code unless you pass `trust=True` (or `--trust` on the command line), so do that only for files from a source you trust. Keep PyTorch up to date, because safe mode has had security fixes.

## Use your own model

Every detector has three stages, and you can replace any of them.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/how-it-works.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/how-it-works-light.svg">
    <img src="assets/how-it-works-light.svg" alt="A photo, video, or stream passes through preprocess, model, and postprocess stages and returns detections. Tiling, TTA, and ensembles are optional wrappers. One detector supports track, evaluate, diff, export, and shadow." width="100%">
  </picture>
</p>

### Load a YOLO ONNX file

If you have a YOLO-style detector as an `.onnx` file, load it directly. It needs only the `onnx` extra, not PyTorch or Ultralytics.

```python
det = odii.load("best.onnx")        # class names come from the file
det("photo.jpg")
```

We've tested exports from YOLOv5, YOLOv8, YOLOv10, YOLO11, and YOLO26. The file must be a detection model with a square input. Tiling, tracking, and evaluation work as they do for built-in models. The [models guide](docs/models.md#yolo-style-onnx-files) lists what's supported.

### Wrap any other network

Write a small class that turns the network's output into `Detections`:

```python
from odii import Pipeline
from odii.pre import Letterbox

det = Pipeline(Letterbox(640), my_model, MyPostprocessor(), class_names=["cat", "dog"])
```

`my_model` can be any PyTorch module, or an ONNX file through `OnnxStage("model.onnx")`. The [custom models guide](docs/custom-models.md) shows how to write `MyPostprocessor`.

## Model licenses

A model file has its own license, separate from ODII's, and loading the file through ODII doesn't change the terms.

- For a built-in model, check the project's repository linked in the [models table](#built-in-models).
- The `v7.pt` and YOLOv9 files download from [MultimediaTechLab/YOLO](https://github.com/MultimediaTechLab/YOLO), whose code is MIT. Most of the weights match the WongKinYiu releases, so check the license there.
- Models trained or exported with Ultralytics (YOLOv8, YOLO11, and others) declare AGPL-3.0 inside the `.onnx` file, even where the download page names another license. ODII warns you when it loads a file that declares GPL or AGPL.
- You can use GPL and AGPL models with ODII, and their terms apply to what you build.
- Training data can have limits too: some public datasets allow only non-commercial use.

Check the terms for your own case. This isn't legal advice.

## Guides and notebooks

| Guide | Covers |
| :--- | :--- |
| [Features](docs/features.md) | Results, filters, zones, tiling, ensembles, video, and tracking |
| [Built-in models](docs/models.md) | Input sizes, accuracy, and your own trained weights |
| [Custom models](docs/custom-models.md) | Connecting your own network |
| [Evaluation](docs/evaluation.md) | Measuring accuracy and comparing two models |
| [Deployment](docs/deployment.md) | ONNX, the HTTP server, speed tests, and the command line |

The nine [example notebooks](examples/README.md) include their outputs, so you can read them on GitHub without running anything. Start with the [quickstart notebook](examples/01_quickstart.ipynb).

## Development

```bash
pip install -e ".[dev]"
pytest                                    # fast tests, no weights needed
ODII_WEIGHTS_DIR=~/weights pytest         # adds parity tests
python scripts/run_notebooks.py           # runs the example notebooks (needs weights)
```

The [test notes](tests/README.md) explain the parity baselines.

The web interface source lives in `frontend/` (React, TypeScript, and Vite) and compiles into `src/odii/ui/static/`. To rebuild the bundle after frontend edits:

```bash
cd frontend && npm install && npm run build
```

## License

ODII is licensed under [Apache-2.0](LICENSE). Earlier versions, published under GPL-3.0, keep that license. ODII includes code from other projects, each with its license file alongside.

<details>
<summary>Included projects</summary>

<br>

| Project | Vendored path | License |
| :--- | :--- | :--- |
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | `src/odii/_vendor/yolox` | Apache-2.0 |
| [LibreYOLO](https://github.com/LibreYOLO/libreyolo) (Darknet layers) | `src/odii/_vendor/darknet` | MIT |

</details>
