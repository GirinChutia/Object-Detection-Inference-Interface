<p align="center">
  <img src="https://raw.githubusercontent.com/GirinChutia/Object-Detection-Inference-Interface/main/assets/hero.svg" alt="ODII: Object Detection Inference Interface. The emblem is a set of fine lines that turn from a circle at the center into a square at the edge." width="100%">
</p>

<h3 align="center">You trained an object detector. Now put it to work.</h3>

<p align="center">
  A Python library, CLI, and local UI for running, evaluating, tracking, and serving object detectors.<br>
  Use your own PyTorch, ONNX, or custom model, or pick from 24 built-ins.
</p>

<p align="center">
  <a href="https://github.com/GirinChutia/Object-Detection-Inference-Interface/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/GirinChutia/Object-Detection-Inference-Interface/ci.yml?branch=main&style=flat-square&logo=github&logoColor=a5e6be&label=CI&labelColor=0f2a22" alt="CI"></a>
  <a href="https://app.codecov.io/gh/GirinChutia/Object-Detection-Inference-Interface"><img src="https://img.shields.io/codecov/c/github/GirinChutia/Object-Detection-Inference-Interface?style=flat-square&logo=codecov&logoColor=a5e6be&label=coverage&labelColor=0f2a22" alt="Coverage"></a>
  <a href="https://github.com/GirinChutia/Object-Detection-Inference-Interface/actions/workflows/codeql.yml"><img src="https://img.shields.io/github/actions/workflow/status/GirinChutia/Object-Detection-Inference-Interface/codeql.yml?branch=main&style=flat-square&logo=github&logoColor=a5e6be&label=CodeQL&labelColor=0f2a22" alt="CodeQL"></a>
  <a href="https://scorecard.dev/viewer/?uri=github.com/GirinChutia/Object-Detection-Inference-Interface"><img src="https://img.shields.io/ossf-scorecard/github.com/GirinChutia/Object-Detection-Inference-Interface?style=flat-square&label=OpenSSF%20Scorecard&labelColor=0f2a22" alt="OpenSSF Scorecard"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-12573f?style=flat-square&logo=python&logoColor=a5e6be&labelColor=0f2a22" alt="Python 3.10+">
  <a href="https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-12573f?style=flat-square&labelColor=0f2a22" alt="License Apache-2.0"></a>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/GirinChutia/Object-Detection-Inference-Interface/blob/main/examples/00_colab_kaggle.ipynb"><img src="https://img.shields.io/badge/Open%20in-Colab-12573f?style=flat-square&logo=googlecolab&logoColor=a5e6be&labelColor=0f2a22" alt="Open in Colab"></a>
  <a href="https://kaggle.com/kernels/welcome?src=https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/examples/00_colab_kaggle.ipynb"><img src="https://img.shields.io/badge/Open%20in-Kaggle-12573f?style=flat-square&logo=kaggle&logoColor=a5e6be&labelColor=0f2a22" alt="Open in Kaggle"></a>
</p>

```python
import odii

det = odii.load("rfdetr-s", weights="Roboflow/rf-detr-small")

det("photo.jpg")                    # find objects
odii.tiled(det)("aerial.jpg")       # catch small objects in large photos
list(odii.track(det, "clip.mp4"))   # follow each object through a video
odii.evaluate(det, "data.yaml")     # measure mAP on labeled photos
odii.export(det, "bundle/", verify_images=["photo.jpg"])  # export to ONNX, to run without PyTorch
```

## Get started

You need Python 3.10 or later.

```bash
pip install pyodii
odii setup
```

`odii setup` lets you select which model runtimes and tools to install (ONNX, PyTorch, RF-DETR and D-FINE, export, evaluation, supervision, or none) and installs only those dependencies.

In Colab, Kaggle, or Jupyter, [use one install cell instead](#colab-kaggle-and-jupyter).

<p align="center">
  <img src="https://raw.githubusercontent.com/GirinChutia/Object-Detection-Inference-Interface/main/assets/cli-demo.gif" alt="Terminal demo installing pyodii, selecting ONNX, RF-DETR/D-FINE, and export runtimes with odii setup checkboxes, then running odii predict, odii export, and odii ui." width="100%">
  <br><sub>Installing <code>pyodii</code>, picking runtimes with <code>odii setup</code>, and running detection, export, and the bundled <code>odii ui</code> workbench</sub>
</p>

Run a built-in detector in Python. The first `odii.load` call downloads RF-DETR small (129 MB). You need the RF-DETR and D-FINE option from `odii setup`.

```python
import odii

det = odii.load("rfdetr-s", weights="Roboflow/rf-detr-small")
found = det("photo.jpg")

found.labels()    # ['person', 'car', 'dog', 'suitcase']
found.scores      # how sure the model is of each one
found.xyxy        # where each one is, in pixels
```

To draw the boxes from the command line instead:

```bash
odii predict rfdetr-s photo.jpg --weights Roboflow/rf-detr-small --save out.jpg
```

ODII runs on Apple silicon GPUs and on the CPU. It also picks an NVIDIA GPU if it finds one, but we haven't tested CUDA.

<details>
<summary>Linux and server setup (OpenCV)</summary>

On a minimal Linux system, such as a `python:3.12-slim` container, OpenCV also needs some system libraries:

```bash
apt-get install -y libgl1 libglib2.0-0 libxcb1
```

On a server without a display, you can use headless OpenCV instead:

```bash
pip uninstall -y opencv-python && pip install --force-reinstall --no-deps opencv-python-headless
```

If you later install a package that depends on `opencv-python`, pip reinstalls the standard build.

</details>

<details>
<summary>Install extras directly (for scripts, Docker, and CI)</summary>

Pass extras directly when installing instead of running `odii setup`, for example `pip install "pyodii[all]"` or `pip install "pyodii[detr,export]"`:

| Extra | Purpose |
| :--- | :--- |
| `detr` | Run RF-DETR and D-FINE (includes `torch`; requires PyTorch 2.6 or later) |
| `torch` | Run YOLO, Faster R-CNN, and custom PyTorch networks |
| `onnx` | Run ONNX models without PyTorch |
| `export` | Export models with `odii export` |
| `eval` | Measure accuracy with `odii.evaluate` or `odii eval` |
| `supervision` | Convert results with `Detections.to_supervision()` |
| `all` | Install all extras above (`onnx`, `torch`, `detr`, `export`, `eval`, `supervision`) |

`odii serve` and `odii ui` need no extra. The `plot` extra adds matplotlib for the deprecated `plot_results`.

To use a specific CUDA or CPU build of PyTorch, install `torch` and `torchvision` together from [pytorch.org](https://pytorch.org/get-started/locally/) before running `odii setup`.

</details>

### Colab, Kaggle, and Jupyter

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GirinChutia/Object-Detection-Inference-Interface/blob/main/examples/00_colab_kaggle.ipynb)
[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/examples/00_colab_kaggle.ipynb)

```python
%pip install -q "pyodii[detr]"
```

The notebook has working demos of detection, tiling, zones, ensembles, model comparison, tracking, frame quality checks, ONNX export, and serving. On Kaggle, turn on Internet in the notebook settings first.

On Colab, PyTorch, torchvision, transformers, and OpenCV are already installed at versions ODII accepts. Pip keeps them and adds ODII and two small packages. Kaggle images are built from Colab's. On plain Jupyter, the command installs PyTorch too. See the [notebook guide](https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/docs/notebooks.md) for optional tools, GPU, and offline use.

## Bring the model you trained

Pass the file your training produced. ODII reads the model type from the file, so you don't write any loading code.

```bash
odii predict best.onnx photo.jpg --save out.jpg      # draw the boxes on a photo
odii predict best.pth photo.jpg --names data.yaml    # run a PyTorch checkpoint
```

```python
import odii

det = odii.load("best.pth", class_names="data.yaml")
found = det("photo.jpg")
```

ODII opens RF-DETR, D-FINE, YOLOX, Faster R-CNN, and Darknet weights, and YOLO models exported to ONNX, including those from Ultralytics. The [trained models guide](https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/docs/trained-models.md) says which file to use for each training tool. If you designed the network yourself, [connect it as a custom model](https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/docs/custom-models.md). ODII doesn't train models.

## Features

Every detector is a three-stage `Pipeline` (`Preprocess`, `Model`, `Postprocess`) that returns a `Detections` object, so wrappers, trackers, evaluators, and exporters work with any built-in, trained, or custom model.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/GirinChutia/Object-Detection-Inference-Interface/main/assets/how-it-works.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/GirinChutia/Object-Detection-Inference-Interface/main/assets/how-it-works-light.svg">
    <img src="https://raw.githubusercontent.com/GirinChutia/Object-Detection-Inference-Interface/main/assets/how-it-works-light.svg" alt="A photo, video, or stream passes through preprocess, model, and postprocess stages to return detections. Tiling, test-time augmentation, and ensembles wrap those three stages. One detector supports track, evaluate, diff, export, and shadow." width="100%">
  </picture>
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>Preprocess and filter</strong><br><br>
      Crop to a region, flag blurry frames, boost contrast, read 16-bit images, and filter results by class, size, or zone.<br><br>
      <a href="https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/docs/features.md#hooks-and-filters">Hooks and filters</a>
    </td>
    <td width="50%" valign="top">
      <strong>Multi-pass and box fusion</strong><br><br>
      Catch small objects with tiling, add flipped or resized passes, and combine several detectors.<br><br>
      <a href="https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/docs/features.md#tiling-test-time-augmentation-and-ensembles">Tiling, TTA, and ensembles</a> &middot; <a href="https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/docs/combining-models.md">Combining models</a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>Video, cameras, and tracking</strong><br><br>
      Read video files, image folders, webcams, and network streams, and keep each object's ID from frame to frame.<br><br>
      <a href="https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/docs/features.md#video-and-streams">Video and streams</a> &middot; <a href="https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/docs/features.md#tracking">Tracking</a>
    </td>
    <td width="50%" valign="top">
      <strong>Measure and compare</strong><br><br>
      Score mAP on labeled photos, compare models with or without labels, and time each stage.<br><br>
      <a href="https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/docs/evaluation.md">Evaluation</a> &middot; <a href="https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/docs/deployment.md#compare-and-benchmark-models">Diff and benchmark</a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>Export and serve</strong><br><br>
      Export self-contained ONNX bundles and check them against PyTorch (<code>odii.export</code>), then serve them over HTTP without PyTorch.<br><br>
      <a href="https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/docs/deployment.md">Deployment</a> &middot; <a href="https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/docs/docker.md">Docker</a>
    </td>
    <td width="50%" valign="top">
      <strong>Extend and inspect</strong><br><br>
      Plug in your own PyTorch network or add-on package, or test settings visually in ODII Studio.<br><br>
      <a href="https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/docs/custom-models.md">Custom models</a> &middot; <a href="#odii-studio">ODII Studio</a>
    </td>
  </tr>
</table>

The [example notebooks](https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/examples/README.md) work through these tasks on real photos and videos. Their output is saved, so you can read them without running anything.

<details>
<summary>Compare Python API, CLI, and Studio support</summary>

| Feature | Python API | CLI | Studio |
| :--- | :--- | :--- | :---: |
| Region crop (ROI) and quality check | `ROICrop`, `InputQualityGate` | | ✓ |
| Contrast boost and 16-bit images | `CLAHE`, `Windowing` | | |
| Tiling | `odii.tiled` | `odii eval --enhancer tiled`, `odii bench --enhancer tiled` | ✓ |
| Test-time augmentation (TTA) | `odii.tta` | `odii eval --enhancer tta`, `odii bench --enhancer tta` | ✓ |
| Ensembles | `odii.ensemble` | | ✓ |
| Box fusion (WBF, NMS, Soft-NMS, DIoU-NMS) | `merge=` | | ✓ |
| Confidence threshold | `conf=` (global or per-class) | `--conf` | ✓ |
| Zone, size, and class filters | `ZoneFilter`, `SizeFilter`, `ClassFilter` | `odii track --classes` | ✓ |
| Save results (image, JSON, CSV, YOLO, COCO) | `odii.io`, `Detections.save` | `--save`, `--json` | ✓ |
| Object tracking (ByteTrack, C-BIoU, BoT-SORT) | `odii.track`, `odii.Tracker` | `odii track` | ✓ |
| Video files, webcams, RTSP, and HTTP streams | `odii.io.stream` | `odii track` | ✓ (files, webcams) |
| Compare two models without labels | `odii.diff` | `odii diff` | ✓ |
| Speed and memory benchmark | `odii.bench` | `odii bench` | ✓ |
| Accuracy on labeled photos (mAP) | `odii.evaluate` | `odii eval` | |
| Rank several models by accuracy and speed | | `odii compare` | |
| Shadow testing on live traffic | `odii.shadow` | | |
| Verified ONNX export | `odii.export` | `odii export` | ✓ |
| HTTP prediction server | | `odii serve` | |
| Custom PyTorch networks | `Pipeline`, `odii.register` | | |

</details>

## Serve a model over HTTP

Export the model once, then send photos to it over HTTP. The server doesn't need PyTorch.

```bash
odii export rfdetr-s --weights Roboflow/rf-detr-small --out bundle/ --verify-image photo.jpg
odii serve bundle/
curl --data-binary @photo.jpg http://127.0.0.1:8080/predict
```

Before writing the bundle, ODII checks that the exported model finds the same objects in your photo as the original. Each response names the model that produced it, so you can trace a result later. Exporting needs the `export` extra. See the [deployment guide](https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/docs/deployment.md), or [run the server in Docker](#run-with-docker).

## ODII Studio

ODII Studio is a local browser UI built on the same pipeline. Open a photo, video, or webcam feed, adjust the settings, and copy the matching Python or CLI command.

```bash
odii ui rfdetr-s                       # download RF-DETR small and open Studio
odii ui best.pth --names data.yaml     # inspect a model you trained
```

<p align="center">
  <picture>
    <source type="image/avif" srcset="https://raw.githubusercontent.com/GirinChutia/Object-Detection-Inference-Interface/main/assets/odii-studio.avif">
    <img src="https://raw.githubusercontent.com/GirinChutia/Object-Detection-Inference-Interface/main/assets/odii-studio.jpg" alt="ODII Studio on a photo of Shibuya Crossing. One model doesn't find any people. Combining two models and tiling the photo raises the count to 94, and a zone keeps the 55 people detected on the crosswalk." width="100%">
  </picture>
  <br><sub>ODII Studio at work on a photo and a video of Shibuya Crossing</sub>
</p>

## Run with Docker

The [Dockerfile](https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/Dockerfile) builds two CPU images: `odii:full` has Studio, export, and every other command, and `odii:serve` is a smaller image that only serves ONNX models, without PyTorch. The images aren't published to a registry, so build them from a clone:

```bash
git clone https://github.com/GirinChutia/Object-Detection-Inference-Interface.git
cd Object-Detection-Inference-Interface
docker build -t odii:full .
docker build --target serve -t odii:serve .
```

Open Studio at <http://127.0.0.1:7860>, with your models in a `weights` folder:

```bash
docker run --rm -p 127.0.0.1:7860:7860 -v "$PWD/weights:/work/weights" -v odii-cache:/home/odii/.cache odii:full
```

Or serve the `bundle/` folder you [exported](#serve-a-model-over-http) at <http://127.0.0.1:8080>:

```bash
docker run --rm -p 127.0.0.1:8080:8080 -v "$PWD/bundle:/models/bundle:ro" odii:serve
```

The [Docker guide](https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/docs/docker.md) covers exporting in a container, request logs, and NVIDIA GPU builds, which we haven't tested.

## Built-in models

These models find the 80 everyday object types in the COCO dataset, such as people, cars, and dogs. ODII downloads RF-DETR and D-FINE for you. For the others, download the weights and pass the path of the file.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/GirinChutia/Object-Detection-Inference-Interface/main/assets/accuracy.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/GirinChutia/Object-Detection-Inference-Interface/main/assets/accuracy-light.svg">
    <img src="https://raw.githubusercontent.com/GirinChutia/Object-Detection-Inference-Interface/main/assets/accuracy-light.svg" alt="Accuracy (AP) of the 24 built-in models on Pascal VOC 2007 test, by family. The best of each: RF-DETR large 76.8, D-FINE extra large 75.8, YOLOv9 compact 73.0, YOLOX extra large 71.9, YOLOv7 70.7, Faster R-CNN ResNet-50 v2 66.5." width="100%">
  </picture>
  <br><sub>Accuracy (AP) of the built-in models on the Pascal VOC 2007 test set</sub>
</p>

| Family | Names | Upstream repository (weights license) |
| :--- | :--- | :--- |
| RF-DETR | `rfdetr-n`, `rfdetr-s`, `rfdetr-m`, `rfdetr-l` | [roboflow/rf-detr](https://github.com/roboflow/rf-detr) |
| D-FINE | `dfine-n`, `dfine-s`, `dfine-m`, `dfine-l`, `dfine-x` | [Peterande/D-FINE](https://github.com/Peterande/D-FINE) |
| Faster R-CNN | `fasterrcnn-r50`, `fasterrcnn-r50v2`, `fasterrcnn-mobilenet`, `fasterrcnn-mobilenet-320` | [pytorch/vision](https://github.com/pytorch/vision) |
| YOLOX | `yolox-s`, `yolox-m`, `yolox-l`, `yolox-x` | [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) |
| YOLOv9 | `yolov9-t`, `yolov9-s`, `yolov9-m`, `yolov9-c` | [WongKinYiu/yolov9](https://github.com/WongKinYiu/yolov9) |
| YOLOv7 | `yolov7` | [WongKinYiu/yolov7](https://github.com/WongKinYiu/yolov7) |
| YOLOv4 | `yolov4` | [AlexeyAB/darknet](https://github.com/AlexeyAB/darknet) |
| YOLOv3 | `yolov3` | [pjreddie/darknet](https://github.com/pjreddie/darknet) |

The [models guide](https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/docs/models.md) has the download links and the [exact scores](https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/docs/models.md#accuracy). A model's size doesn't tell you its speed, so [time the models](https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/docs/evaluation.md#compare-several-models) on your own computer. Model weights have their own licenses, separate from ODII's, so check them before you ship a product.

## Trust and verification

- [SECURITY.md](https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/SECURITY.md): vulnerability reporting and supported versions
- [Verify a release](https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/docs/deployment.md#verify-a-release): build provenance for `0.2.0` and later
- [CHANGELOG.md](https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/CHANGELOG.md): release notes
- [CITATION.cff](https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/CITATION.cff): citation metadata
- [CODE_OF_CONDUCT.md](https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/CODE_OF_CONDUCT.md): community rules

## Contribute

See [CONTRIBUTING.md](https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/CONTRIBUTING.md) before opening a pull request.

```bash
pip install -e ".[dev]"
pytest                                        # fast tests, no weights needed
ODII_WEIGHTS_DIR=~/weights pytest             # also checks results against saved baselines
cd frontend && npm install && npm run build   # rebuilds Studio
```

The [test notes](https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/tests/README.md) explain the baselines.

## License

ODII is licensed under [Apache-2.0](https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/LICENSE), with attribution in [NOTICE](https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/NOTICE).

Third-party parts keep their own licenses:

- Vendored [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache-2.0) and [LibreYOLO](https://github.com/LibreYOLO/libreyolo) Darknet layers (MIT): alongside the source in `src/odii/_vendor`
- Studio fonts (SIL Open Font License 1.1): [`src/odii/ui/static/FONTS-LICENSE.txt`](https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/src/odii/ui/static/FONTS-LICENSE.txt)
- Frontend JavaScript packages: [`src/odii/ui/static/THIRD-PARTY-LICENSES.txt`](https://github.com/GirinChutia/Object-Detection-Inference-Interface/blob/main/src/odii/ui/static/THIRD-PARTY-LICENSES.txt)

<sub>The Studio clip uses footage from [Shibuya Crossing, Tokyo, Japan (video)](https://commons.wikimedia.org/wiki/File:Shibuya_Crossing,_Tokyo,_Japan_%28video%29.webm) by Basile Morin, edited. The footage and the clip are licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).</sub>
