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

## Install

You need Python 3.10 or later.

```bash
pip install "odii[detr] @ git+https://github.com/GirinChutia/Object-Detection-Inference-Interface.git"
```

The first `odii.load` in the example downloads the RF-DETR small weights (129 MB). ODII uses CUDA (untested), Apple silicon (MPS), or the CPU, in that order.

<details>
<summary>Other install extras</summary>

Replace or combine extras, for example `odii[detr,export]`:

| Extra | Purpose |
| :--- | :--- |
| `detr` | Run RF-DETR and D-FINE (includes `torch`; requires PyTorch 2.6 or later) |
| `torch` | Run YOLO models and custom PyTorch networks |
| `onnx` | Run ONNX models without PyTorch |
| `export` | Export models with `odii export` |
| `eval` | Measure accuracy with `odii.evaluate` or `odii eval` |
| `supervision` | Convert results with `Detections.to_supervision()` |

To use a specific CUDA or CPU build of PyTorch, install it from [pytorch.org](https://pytorch.org/get-started/locally/) first.

</details>

## ODII Studio

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/studio-demo.webp">
    <source media="(prefers-color-scheme: light)" srcset="assets/studio-demo-light.webp">
    <img src="assets/studio-demo-light.webp" alt="ODII Studio product demo: launching odii ui rfdetr-s dfine-s on Apple Silicon MPS, opening the Model manager to switch between loaded detectors on Shibuya Crossing (8 vs 55 detections), sliding the label-free Compare curtain between dfine-s Single (55) and rfdetr-s Tiled (119, +64), tracking highway traffic with ByteTrack IDs and trails, profiling stage latency and exporting a verified ONNX bundle, copying reproducible CLI and tiled Python code, and ending with pip install and odii ui" width="100%">
  </picture>
</p>

Studio is a browser workbench that runs on your computer. Use it to inspect detections, compare two runs, track video, benchmark, and export.

```bash
odii ui                                 # choose a model in the browser
odii ui rfdetr-s dfine-s                # start with two models to compare
odii ui best.pth --names data.yaml      # start with your own model
```

## Use your own model

Give ODII the file your training produced, and it works out which model it is:

```bash
odii predict best.onnx photo.jpg                       # YOLO-style ONNX, such as an Ultralytics export
odii predict best.pth photo.jpg --names data.yaml      # RF-DETR, D-FINE, or YOLOX checkpoint
```

The [trained models guide](docs/trained-models.md) lists which file to use for each training tool. To plug in a network of your own, see [custom models](docs/custom-models.md).

## Serve over HTTP

Export a model to an ONNX bundle and serve it without PyTorch. Export needs the `export` extra.

```bash
odii export rfdetr-s --weights Roboflow/rf-detr-small --out bundle/ --verify-image photo.jpg
odii serve bundle/
curl --data-binary @photo.jpg http://127.0.0.1:8080/predict
```

The [deployment guide](docs/deployment.md) covers export checks, and the [Docker guide](docs/docker.md) runs the server and Studio in containers.

## Built-in models

The built-in models detect the 80 COCO classes. RF-DETR and D-FINE download weights from Hugging Face. For the YOLO models, download the file and pass its path as `weights`.

| Family | Names | Weights license |
| :--- | :--- | :--- |
| RF-DETR | `rfdetr-n` `-s` `-m` `-l` | See [roboflow/rf-detr](https://github.com/roboflow/rf-detr) |
| D-FINE | `dfine-n` `-s` `-m` `-l` `-x` | See [Peterande/D-FINE](https://github.com/Peterande/D-FINE) |
| YOLOX | `yolox-s` `-m` `-l` `-x` | See [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) |
| YOLOv9 | `yolov9-t` `-s` `-m` `-c` | See [WongKinYiu/yolov9](https://github.com/WongKinYiu/yolov9) |
| YOLOv7 | `yolov7` | See [WongKinYiu/yolov7](https://github.com/WongKinYiu/yolov7) |
| YOLOv4 | `yolov4` | See [AlexeyAB/darknet](https://github.com/AlexeyAB/darknet) |
| YOLOv3 | `yolov3` | See [pjreddie/darknet](https://github.com/pjreddie/darknet) |

Model weights have their own licenses, separate from ODII's. The [models guide](docs/models.md) has download links, license notes, and accuracy for all 20 models.

## Documentation

| Guide | Covers |
| :--- | :--- |
| [Features](docs/features.md) | Results, filters, zones, tiling, ensembles, video, and tracking |
| [Trained models](docs/trained-models.md) | Loading a model you trained |
| [Built-in models](docs/models.md) | Weights, input sizes, accuracy, and ONNX layouts |
| [Custom models](docs/custom-models.md) | Connecting your own network |
| [Evaluation](docs/evaluation.md) | Measuring accuracy and comparing models |
| [Deployment](docs/deployment.md) | ONNX export, the HTTP server, benchmarks, and the command line |
| [Docker](docs/docker.md) | Running Studio and the server in containers |

The [example notebooks](examples/README.md) show these features with saved outputs. Start with the [quickstart](examples/01_quickstart.ipynb).

## Development

```bash
pip install -e ".[dev]"
pytest                                        # fast tests, no weights needed
ODII_WEIGHTS_DIR=~/weights pytest             # adds parity tests
cd frontend && npm install && npm run build   # rebuilds Studio
```

See the [test notes](tests/README.md) for parity baselines.

## License

ODII is licensed under [Apache-2.0](LICENSE). Earlier versions published under GPL-3.0 keep that license. Vendored [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache-2.0) and [LibreYOLO](https://github.com/LibreYOLO/libreyolo) Darknet layers (MIT) keep their licenses alongside the source in `src/odii/_vendor`.
