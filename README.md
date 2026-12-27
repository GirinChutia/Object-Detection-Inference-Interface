<p align="center">
  <img src="assets/hero.svg" alt="ODII: Object Detection Inference Interface. The emblem is a set of fine lines that turn from a circle at the center into a square at the edge." width="100%">
</p>

<h3 align="center">You trained an object detector. Now put it to work.</h3>

<p align="center">
  Load your own model or one of 24 built-in ones, see what it finds, compare it with others, and serve it over HTTP.<br>
  The same code runs RF-DETR, D-FINE, Faster R-CNN, and YOLO models.
</p>

<p align="center">
  <a href="https://github.com/GirinChutia/Object-Detection-Inference-Interface/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/GirinChutia/Object-Detection-Inference-Interface/ci.yml?branch=main&style=flat-square&logo=github&logoColor=a5e6be&label=CI&labelColor=0f2a22" alt="CI"></a>
  <a href="https://github.com/GirinChutia/Object-Detection-Inference-Interface/actions/workflows/codeql.yml"><img src="https://img.shields.io/github/actions/workflow/status/GirinChutia/Object-Detection-Inference-Interface/codeql.yml?branch=main&style=flat-square&logo=github&logoColor=a5e6be&label=CodeQL&labelColor=0f2a22" alt="CodeQL"></a>
  <a href="https://scorecard.dev/viewer/?uri=github.com/GirinChutia/Object-Detection-Inference-Interface"><img src="https://img.shields.io/ossf-scorecard/github.com/GirinChutia/Object-Detection-Inference-Interface?style=flat-square&label=OpenSSF%20Scorecard&labelColor=0f2a22" alt="OpenSSF Scorecard"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-12573f?style=flat-square&logo=python&logoColor=a5e6be&labelColor=0f2a22" alt="Python 3.10+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-12573f?style=flat-square&labelColor=0f2a22" alt="License Apache-2.0"></a>
</p>

<p align="center">
  <picture>
    <source type="image/avif" srcset="assets/odii-studio.avif">
    <img src="assets/odii-studio.jpg" alt="ODII Studio on a photo of Shibuya Crossing. One model finds no people. Combining two models and tiling the photo raises the count to 94, and a zone keeps the 55 people on the crosswalk." width="100%">
  </picture>
  <br><sub>ODII Studio at work on a photo and a video of Shibuya Crossing</sub>
</p>

## Get started

You need Python 3.10 or later.

```bash
pip install "odii[detr] @ git+https://github.com/GirinChutia/Object-Detection-Inference-Interface.git"
odii ui rfdetr-s
```

The second command downloads RF-DETR small (129 MB) and opens ODII Studio, the app in the clip above. Studio runs in your browser, on your own computer. Drop in a photo or video to see what the model finds.

To do the same in Python:

```python
import odii

det = odii.load("rfdetr-s", weights="Roboflow/rf-detr-small")
found = det("photo.jpg")

found.labels()    # ['person', 'car', 'dog', 'suitcase']
found.scores      # how sure the model is of each one
found.xyxy        # where each one is, in pixels
```

ODII runs on Apple silicon GPUs and on the CPU. It also picks an NVIDIA GPU if it finds one, but we haven't tested CUDA.

<details>
<summary>Other install extras</summary>

The command above installs the `detr` extra. Swap it or add others, for example `odii[detr,export]`:

| Extra | Purpose |
| :--- | :--- |
| `detr` | Run RF-DETR and D-FINE (includes `torch`; requires PyTorch 2.6 or later) |
| `torch` | Run YOLO, Faster R-CNN, and custom PyTorch networks |
| `onnx` | Run ONNX models without PyTorch |
| `export` | Export models with `odii export` |
| `eval` | Measure accuracy with `odii.evaluate` or `odii eval` |
| `supervision` | Convert results with `Detections.to_supervision()` |

To use a specific CUDA or CPU build of PyTorch, install it from [pytorch.org](https://pytorch.org/get-started/locally/) first.

</details>

## Bring the model you trained

Pass the file your training produced. ODII reads the model type from it, so you don't write any loading code.

```bash
odii ui best.pth --names data.yaml                   # open it in Studio
odii predict best.onnx photo.jpg --save out.jpg      # draw the boxes on a photo
```

ODII opens RF-DETR, D-FINE, YOLOX, Faster R-CNN, and Darknet weights, and YOLO models exported to ONNX, including those from Ultralytics. The [trained models guide](docs/trained-models.md) says which file to use for each training tool. If you designed the network yourself, [connect it as a custom model](docs/custom-models.md). ODII doesn't train models.

## Improve, measure, and compare models

| Task | Code | Guide |
| :--- | :--- | :--- |
| Find small objects in large photos | `odii.tiled(det)` | [Tiling](docs/features.md#tiling-test-time-augmentation-and-ensembles) |
| Follow each object through a video | `odii.track(det, "clip.mp4")` | [Tracking](docs/features.md#tracking) |
| Measure accuracy on your labeled photos | `odii.evaluate(det, "data.yaml")` | [Evaluation](docs/evaluation.md) |
| Choose between several models | `odii compare data.yaml a.onnx b.onnx` | [Comparing models](docs/evaluation.md#compare-several-models) |
| See what a new model changes, without labels | `odii.diff(old, new, photos)` | [Comparing on unlabeled photos](docs/deployment.md#compare-and-benchmark-models) |
| Run a model without PyTorch | `odii.export(det, "bundle/")` | [Export](docs/deployment.md#onnx-export-and-serving) |

Measuring accuracy needs the `eval` extra. The [features guide](docs/features.md) also covers zones, filters, and combining models.

The [example notebooks](examples/README.md) work through these tasks on real photos and videos. Their output is saved, so you can read them without running anything.

## Serve a model over HTTP

Export the model once, then send photos to it over HTTP. The server doesn't need PyTorch.

```bash
odii export rfdetr-s --weights Roboflow/rf-detr-small --out bundle/ --verify-image photo.jpg
odii serve bundle/
curl --data-binary @photo.jpg http://127.0.0.1:8080/predict
```

Before it writes the bundle, ODII checks that the exported model finds the same objects in your photo as the original. Each answer names the model that gave it, so you can trace a result later. Exporting needs the `export` extra. See the [deployment guide](docs/deployment.md), or [run the server in Docker](docs/docker.md).

## All features

A check mark means you can use the feature in ODII Studio. The rest work from Python or the command line.

| Feature | What it does | Studio | Code |
| :--- | :--- | :---: | :--- |
| **Before the model** | | | |
| Region crop (ROI) | Searches one part of the photo | ✓ | `ROICrop` |
| Image quality check | Flags blurry, badly exposed, or blank photos | ✓ | `InputQualityGate` |
| Contrast boost (CLAHE) | Brings out detail in low-contrast photos | | `CLAHE` |
| 16-bit images | Runs X-rays, depth maps, and other high-bit-depth images | | `Windowing` |
| **More than one pass** | | | |
| Tiling | Searches a large photo piece by piece for small objects | ✓ | `odii.tiled` |
| Test-time augmentation (TTA) | Searches flipped and resized copies too | ✓ | `odii.tta` |
| Ensembles | Combines the results of several models | ✓ | `odii.ensemble` |
| **Merging overlapping boxes** | | | |
| Weighted Boxes Fusion (WBF) | Averages them | ✓ | `merge="wbf"` |
| Non-maximum suppression (NMS) | Keeps the box with the best score | ✓ | `merge="nms"` |
| Soft-NMS | Lowers the scores of overlapping boxes | ✓ | `merge="soft_nms"` |
| DIoU-NMS | Works like NMS, but spares objects that sit side by side | ✓ | `merge="diou_nms"` |
| **After the model** | | | |
| Confidence threshold | Hides boxes with low scores. Python can set one per class | ✓ | `conf=` |
| Zone, size, and class filters | Keep only the boxes you want | ✓ | `ZoneFilter`, `SizeFilter`, `ClassFilter` |
| Save results | Writes an annotated image, JSON, CSV, YOLO, or COCO file | ✓ | `odii.io` |
| **Video** | | | |
| Object tracking | Gives each object an ID with ByteTrack, C-BIoU, or BoT-SORT | ✓ | `odii.track` |
| Cameras and streams | Reads video files, webcams, RTSP, and HTTP. Studio takes files and webcams | ✓ | `odii.io.stream` |
| **Measure and compare** | | | |
| Compare two models | Shows where they disagree, without labels | ✓ | `odii.diff` |
| Speed and memory | Times each stage of a model | ✓ | `odii.bench` |
| Accuracy | Scores a model on your labeled photos (mAP) | | `odii.evaluate` |
| Rank several models | Measures accuracy and speed in one table | | `odii compare` |
| Shadow testing | Tries a new model on live traffic without changing the results | | `odii.shadow` |
| **Put it to use** | | | |
| ONNX export | Saves a model that runs without PyTorch, and checks it against the original | ✓ | `odii.export` |
| HTTP server | Takes a photo and returns the objects | | `odii serve` |
| Docker | Runs the server and Studio in containers | | [Guide](docs/docker.md) |
| Your own network | Connects a custom PyTorch model | | [Guide](docs/custom-models.md) |
| Copy code | Gives you the Python for what you set up on screen | ✓ | |

The [features guide](docs/features.md) shows how to use them. To choose a merge method, read [Combine models, passes, and tiles](docs/combining-models.md).

## Built-in models

These models find the 80 everyday object types in the COCO dataset, such as people, cars, and dogs. ODII downloads RF-DETR and D-FINE for you. For the others, download the weights and pass the path of the file.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/accuracy.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/accuracy-light.svg">
    <img src="assets/accuracy-light.svg" alt="Accuracy (AP) of the 24 built-in models on Pascal VOC 2007 test, by family. The best of each: RF-DETR large 76.8, D-FINE extra large 75.8, YOLOv9 compact 73.0, YOLOX extra large 71.9, YOLOv7 70.7, Faster R-CNN ResNet-50 v2 66.5." width="100%">
  </picture>
</p>

| Family | Names | Weights license |
| :--- | :--- | :--- |
| RF-DETR | `rfdetr-n` `-s` `-m` `-l` | See [roboflow/rf-detr](https://github.com/roboflow/rf-detr) |
| D-FINE | `dfine-n` `-s` `-m` `-l` `-x` | See [Peterande/D-FINE](https://github.com/Peterande/D-FINE) |
| Faster R-CNN | `fasterrcnn-r50` `-r50v2` `-mobilenet` `-mobilenet-320` | See [pytorch/vision](https://github.com/pytorch/vision) |
| YOLOX | `yolox-s` `-m` `-l` `-x` | See [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) |
| YOLOv9 | `yolov9-t` `-s` `-m` `-c` | See [WongKinYiu/yolov9](https://github.com/WongKinYiu/yolov9) |
| YOLOv7 | `yolov7` | See [WongKinYiu/yolov7](https://github.com/WongKinYiu/yolov7) |
| YOLOv4 | `yolov4` | See [AlexeyAB/darknet](https://github.com/AlexeyAB/darknet) |
| YOLOv3 | `yolov3` | See [pjreddie/darknet](https://github.com/pjreddie/darknet) |

The [models guide](docs/models.md) has the download links and the [exact scores](docs/models.md#accuracy). Parameters show a model's size, not its speed, so [time the models](docs/evaluation.md#compare-several-models) on your own computer. Model weights have their own licenses, separate from ODII's, so check them before you ship a product.

## Trust and verification

Read [SECURITY.md](SECURITY.md) for vulnerability reporting and supported versions, and follow [Verify a release](docs/deployment.md#verify-a-release) to check build provenance after `0.2.0` (or a prerelease) ships. See [CHANGELOG.md](CHANGELOG.md) for release notes, [CITATION.cff](CITATION.cff) for citation metadata, and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community rules. OpenSSF Scorecard results are published on the [Scorecard viewer](https://scorecard.dev/viewer/?uri=github.com/GirinChutia/Object-Detection-Inference-Interface).

## Contribute

See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

```bash
pip install -e ".[dev]"
pytest                                        # fast tests, no weights needed
ODII_WEIGHTS_DIR=~/weights pytest             # also checks results against saved baselines
cd frontend && npm install && npm run build   # rebuilds Studio
```

The [test notes](tests/README.md) explain the baselines.

## License

ODII is licensed under [Apache-2.0](LICENSE), with attribution in [NOTICE](NOTICE). Earlier versions published under GPL-3.0 keep that license. Vendored [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache-2.0) and [LibreYOLO](https://github.com/LibreYOLO/libreyolo) Darknet layers (MIT) keep their licenses alongside the source in `src/odii/_vendor`. Bundled Studio fonts keep the SIL Open Font License 1.1 in [`src/odii/ui/static/FONTS-LICENSE.txt`](src/odii/ui/static/FONTS-LICENSE.txt), and bundled frontend JavaScript packages keep their licenses in [`src/odii/ui/static/THIRD-PARTY-LICENSES.txt`](src/odii/ui/static/THIRD-PARTY-LICENSES.txt).

<sub>The Studio clip uses footage from [Shibuya Crossing, Tokyo, Japan (video)](https://commons.wikimedia.org/wiki/File:Shibuya_Crossing,_Tokyo,_Japan_%28video%29.webm) by Basile Morin, edited. The footage and the clip are licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).</sub>
