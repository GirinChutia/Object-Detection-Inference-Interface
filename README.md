<p align="center">
  <img src="assets/hero.svg" alt="ODII: Object Detection Inference Interface. The emblem is a set of fine lines that turn from a circle at the center into a square at the edge." width="100%">
</p>

<h3 align="center">Run, track, evaluate, and deploy any object detector from one Python object.</h3>

<p align="center">
  <a href="https://github.com/GirinChutia/Object-Detection-Inference-Interface/actions/workflows/ci.yml"><img src="https://github.com/GirinChutia/Object-Detection-Inference-Interface/actions/workflows/ci.yml/badge.svg?style=flat-square" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-12573f?style=flat-square&logo=python&logoColor=a5e6be&labelColor=0f2a22" alt="Python 3.10+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-12573f?style=flat-square&labelColor=0f2a22" alt="License Apache-2.0"></a>
</p>

```python
import odii

det = odii.load("rfdetr-s", weights="Roboflow/rf-detr-small")

det("photo.jpg")                    # find objects
odii.tiled(det)("aerial.jpg")       # find small objects in a large image
odii.track(det, "sleigh.mp4")       # follow each object through a video
odii.evaluate(det, "data.yaml")     # measure accuracy on your own images
odii.export(det, "bundle/")         # run without PyTorch
```

Built-in models detect 80 COCO classes. For your own classes, [load the model you trained](#use-your-own-model).

## Quickstart

Requires Python 3.10 or later.

```bash
pip install "odii[detr] @ git+https://github.com/GirinChutia/Object-Detection-Inference-Interface.git"
```

The first run downloads the RF-DETR small weights (129 MB):

```python
import cv2
import odii

det = odii.load("rfdetr-s", weights="Roboflow/rf-detr-small")
image = cv2.imread("photo.jpg")
dets = det(image)

print(dets.labels())            # for example ['person', 'car', 'dog', 'suitcase']
print(dets.xyxy)                # boxes in pixels of the input image
dets.save(image, "out.jpg")     # image with boxes drawn
```

ODII selects CUDA (untested), Apple Silicon (MPS), or CPU in that order.

<details>
<summary>Other install extras</summary>

To use a specific CUDA or CPU build of PyTorch, install it from [pytorch.org](https://pytorch.org/get-started/locally/) before installing ODII. For local development, run `pip install -e ".[detr]"` from a clone of the repository.

Replace or combine extras as needed, for example `odii[detr,export]`:

| Extra | Purpose |
| :--- | :--- |
| `detr` | Run RF-DETR and D-FINE (includes `torch`; requires PyTorch 2.6 or later) |
| `torch` | Run YOLO models and custom PyTorch networks |
| `onnx` | Run ONNX models without PyTorch |
| `export` | Export models with `odii export` |
| `eval` | Measure accuracy with `odii.evaluate` or `odii eval` |
| `supervision` | Convert results with `Detections.to_supervision()` |

</details>

## Find small objects

A detector resizes large photos to its input dimensions, which can drop small objects. Tiling runs the detector on overlapping crops closer to full resolution and merges the detections.

```python
dets = odii.tiled(det, tile_size=416)(image)
```

<p align="center">
  <img src="assets/small-objects.webp" alt="The same view of Shibuya Crossing twice. One pass gives 2 detections. Tiling gives 91, with boxes around people and vehicles." width="100%">
  <br><sub>RF-DETR small, <code>conf=0.25</code>. Yellow boxes mark people, blue mark vehicles, and white mark other classes. Photo: David Kernan, <a href="examples/images/SOURCES.md">CC BY 4.0</a></sub>
</p>

[Tiling options](docs/features.md#tiling-test-time-augmentation-and-ensembles) &nbsp;&middot;&nbsp; [Notebook 3](examples/03_small_and_hard_objects.ipynb)

## Track objects in video

Tracking assigns an integer ID to each object across frames and works with any detected class.

```python
for frame in odii.track(det, "sleigh.mp4"):
    print(frame.detections.track_ids, frame.detections.labels())
```

<p align="center">
  <img src="assets/sleigh-tracking.webp" alt="Clip of a horse-drawn sleigh passing a herd of elk in the snow. The horses keep the number 8 as they cross the picture, and the driver, passengers, and elk have their own boxes." width="100%">
  <br><sub>The horses keep ID 8 as they pass behind the elk. Video: <a href="https://commons.wikimedia.org/wiki/File:Sleigh_Rides_on_the_National_Elk_Refuge.webm">USFWS Mountain-Prairie</a> (public domain)</sub>
</p>

Because COCO has no elk class, the detector alternates between labels like cow and horse on the elk. Passing `class_groups` lets related labels share an ID:

```python
odii.track(det, "sleigh.mp4", class_groups=[["horse", "cow", "sheep", "dog", "bear", "elephant"]])
```

Pass `tracker="botsort"` when the camera moves. Both trackers match by position rather than appearance, so IDs can swap when objects cross.

[Tracking guide](docs/features.md#tracking) &nbsp;&middot;&nbsp; [Notebook 8](examples/08_object_tracking.ipynb)

## Evaluate and compare

Score two detectors on labeled data with a 95% confidence interval on the AP difference:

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

VOC photos are small and show large objects, so test tiling on your own high-resolution data. To benchmark multiple models in one table on the public `voc2007` split (or your own dataset), run:

```bash
odii compare voc2007 yolox-s=yolox_s.pth rfdetr-s --export
```

Without labels, `odii.diff` reports where two models disagree, and `odii.shadow` runs a candidate model alongside production traffic. Evaluation requires the `eval` extra.

[Evaluation guide](docs/evaluation.md) &nbsp;&middot;&nbsp; [Notebook 7](examples/07_compare_and_monitor.ipynb)

## Deploy without PyTorch

Export a detector to an ONNX bundle and serve it over HTTP. ODII verifies the exported model against PyTorch and skips writing the bundle if outputs diverge.

```bash
odii export rfdetr-s --weights Roboflow/rf-detr-small --out bundle/ --verify-image photo.jpg
odii serve bundle/ --port 8080
curl --data-binary @photo.jpg http://127.0.0.1:8080/predict
```

Export requires the `export` extra; serving requires only `onnx`. All 20 built-in models export to ONNX FP32 within 0.1 AP of PyTorch on the full VOC2007 test set. Passing `--half` halves the file size (unsupported on D-FINE and RF-DETR large), and latency varies by hardware.

[Deployment guide](docs/deployment.md) &nbsp;&middot;&nbsp; [Notebook 6](examples/06_deploy_onnx_and_serve.ipynb)

## ODII Studio

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/studio-demo.webp">
    <source media="(prefers-color-scheme: light)" srcset="assets/studio-demo-light.webp">
    <img src="assets/studio-demo-light.webp" alt="ODII Studio product demo: launching odii ui rfdetr-s dfine-s on Apple Silicon MPS, opening the Model manager to switch between loaded detectors on Shibuya Crossing (8 vs 55 detections), sliding the label-free Compare curtain between dfine-s Single (55) and rfdetr-s Tiled (119, +64), tracking highway traffic with ByteTrack IDs and trails, profiling stage latency and exporting a verified ONNX bundle, copying reproducible CLI and tiled Python code, and ending with pip install and odii ui" width="100%">
  </picture>
  <br><sub>Inspect, compare, track, benchmark, and export detectors locally with <code>odii ui</code>.</sub>
</p>

Start the browser workbench to inspect detections, diff two runs with a split curtain, stream video tracking, run `odii bench`, export ONNX bundles, and copy matching Python or CLI commands:

```bash
odii ui
odii ui rfdetr-s
odii ui rfdetr-s dfine-s
odii ui best.pth --names data.yaml
odii ui bundle/ --port 7860 --no-open
```

Preload multiple models on startup, or load additional built-in and local models anytime from the **Model manager** in the top bar or the **Catalog** tab to switch detectors or compare them side by side in **Compare**. The server binds to `127.0.0.1:7860` by default and needs no extra Python packages beyond the runtime for the loaded model.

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

PyTorch scores ran on an Apple M5 GPU, and exported FP32 scores ran with CoreML on the same Mac. AP is COCO average precision (IoU 0.50 to 0.95) for COCO-trained models evaluated zero-shot on the 20 VOC classes, so these numbers are not comparable to published COCO or VOC benchmarks; see the [models guide](docs/models.md#accuracy) for breakdowns by object size.

| Model | Names | Weights | Weights license |
| :--- | :--- | :--- | :--- |
| RF-DETR | `rfdetr-n` `-s` `-m` `-l` | [Hugging Face](https://huggingface.co/Roboflow) or `.pth` | See [roboflow/rf-detr](https://github.com/roboflow/rf-detr) |
| D-FINE | `dfine-n` `-s` `-m` `-l` `-x` | [Hugging Face](https://huggingface.co/ustc-community) or [`.pth`](https://github.com/Peterande/D-FINE#model-zoo) | See [Peterande/D-FINE](https://github.com/Peterande/D-FINE) |
| YOLOX | `yolox-s` `-m` `-l` `-x` | [`.pth`](https://github.com/Megvii-BaseDetection/YOLOX#benchmark) | See [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) |
| YOLOv9 | `yolov9-t` `-s` `-m` `-c` | [`.pt`](https://github.com/MultimediaTechLab/YOLO/releases/tag/v1.0-alpha) | See [WongKinYiu/yolov9](https://github.com/WongKinYiu/yolov9) |
| YOLOv7 | `yolov7` | [`v7.pt`](https://github.com/MultimediaTechLab/YOLO/releases/tag/v1.0-alpha) | See [WongKinYiu/yolov7](https://github.com/WongKinYiu/yolov7) |
| YOLOv4 | `yolov4` | [`.weights`](https://github.com/AlexeyAB/darknet#pre-trained-models) | See [AlexeyAB/darknet](https://github.com/AlexeyAB/darknet) |
| YOLOv3 | `yolov3` | [`.weights`](https://pjreddie.com/media/files/yolov3.weights) | See [pjreddie/darknet](https://github.com/pjreddie/darknet) |

Only Hugging Face weights download automatically; for YOLO models, download the checkpoint and pass its local path as `weights`. Checkpoints load in PyTorch safe mode, refusing pickled code unless you pass `trust=True` (or `--trust`).

Model weights keep their upstream licenses, separate from ODII's Apache-2.0 license (see the repository links in the table; note that `v7.pt` and YOLOv9 weights come from [MultimediaTechLab/YOLO](https://github.com/MultimediaTechLab/YOLO) but mostly correspond to WongKinYiu releases). ODII warns when an `.onnx` file declares GPL or AGPL, such as exports from Ultralytics, and some public training datasets restrict commercial use.

## Use your own model

Give ODII the file your training produced. It reads from the file which model it is:

```bash
odii predict best.onnx photo.jpg                       # YOLO-style ONNX, such as an Ultralytics export
odii predict best.pth photo.jpg --names data.yaml      # RF-DETR, D-FINE, or YOLOX checkpoint
odii ui best.pth --names data.yaml                     # the same model in ODII Studio
```

```python
det = odii.load("best.pth", class_names="data.yaml")
```

The [trained models guide](docs/trained-models.md) lists which file to use for each training tool, and when you need class names or an input size.

### How it works

Every detector runs through three replaceable stages:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/how-it-works.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/how-it-works-light.svg">
    <img src="assets/how-it-works-light.svg" alt="A photo, video, or stream passes through preprocess, model, and postprocess stages and returns detections. Tiling, TTA, and ensembles are optional wrappers. One detector supports track, evaluate, diff, export, and shadow." width="100%">
  </picture>
</p>

YOLO-style `.onnx` files need only the `onnx` extra. We tested YOLOv5, YOLOv8, YOLOv10, YOLO11, and YOLO26 exports; see the [models guide](docs/models.md#yolo-style-onnx-files) for the layouts ODII reads.

### Custom PyTorch or ONNX networks

Pass any PyTorch module, or an ONNX file wrapped with `OnnxStage("model.onnx")`, into `Pipeline`:

```python
from odii import Pipeline
from odii.pre import Letterbox

det = Pipeline(Letterbox(640), my_model, MyPostprocessor(), class_names=["cat", "dog"])
```

The [custom models guide](docs/custom-models.md) shows how to implement `MyPostprocessor`.

## Documentation

| Guide | Covers |
| :--- | :--- |
| [Features](docs/features.md) | Results, filters, zones, tiling, ensembles, video, and tracking |
| [Trained models](docs/trained-models.md) | Loading a model you trained, in Python, on the command line, and in Studio |
| [Built-in models](docs/models.md) | Input sizes, accuracy, and ONNX layouts |
| [Custom models](docs/custom-models.md) | Connecting your own network |
| [Evaluation](docs/evaluation.md) | Measuring accuracy and comparing two models |
| [Deployment](docs/deployment.md) | ONNX, the HTTP server, benchmarks, and the CLI |
| [Docker](docs/docker.md) | Running Studio and the server in containers, and tracing results to a model |

Nine [example notebooks](examples/README.md) include saved outputs on GitHub, starting with the [quickstart notebook](examples/01_quickstart.ipynb).

## Development

```bash
pip install -e ".[dev]"
pytest                                    # fast tests, no weights needed
ODII_WEIGHTS_DIR=~/weights pytest         # adds parity tests
cd frontend && npm install && npm run build   # rebuilds src/odii/ui/static/
```

See the [test notes](tests/README.md) for parity baselines, and run `python scripts/run_notebooks.py` to execute the notebooks (requires weights).

## License

ODII is licensed under [Apache-2.0](LICENSE); earlier versions published under GPL-3.0 keep that license. Vendored code keeps its original license alongside the source: [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache-2.0) in `src/odii/_vendor/yolox` and [LibreYOLO](https://github.com/LibreYOLO/libreyolo) Darknet layers (MIT) in `src/odii/_vendor/darknet`.
