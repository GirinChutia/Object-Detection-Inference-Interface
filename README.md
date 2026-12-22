<p align="center">
  <img src="assets/banner.svg" alt="ODII: Object Detection Inference Interface" width="100%">
</p>

<p align="center">
  <a href="https://github.com/GirinChutia/Object-Detection-Inference-Interface/actions/workflows/ci.yml"><img src="https://github.com/GirinChutia/Object-Detection-Inference-Interface/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/pytorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.1+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-blue" alt="License GPL-3.0"></a>
</p>

<p align="center">
  Run <strong>YOLOX</strong>, <strong>YOLOv3</strong>, <strong>YOLOv4</strong>, <strong>YOLOv6</strong> and <strong>YOLOv7</strong> through one PyTorch API.<br>
  Upstream pre/post-processing preserved — three small stages you can swap or reuse for your own detector.
</p>

<p align="center">
  <a href="#install">Install</a> &nbsp;&middot;&nbsp;
  <a href="#models">Models</a> &nbsp;&middot;&nbsp;
  <a href="#how-it-works">Pipeline</a> &nbsp;&middot;&nbsp;
  <a href="#working-with-results">API</a> &nbsp;&middot;&nbsp;
  <a href="#onnx-export-and-serving">ONNX &amp; serving</a> &nbsp;&middot;&nbsp;
  <a href="#command-line">CLI</a> &nbsp;&middot;&nbsp;
  <a href="#your-own-models">Custom models</a> &nbsp;&middot;&nbsp;
  <a href="#development">Development</a>
</p>

---

<table>
  <tr>
    <td width="48%" valign="top">
      <img src="assets/models-compare.gif" alt="All five ODII models (YOLOv7, YOLOX-s, YOLOv6-s, YOLOv4, YOLOv3) running on test_image.jpg at conf=0.5, iou=0.45" width="100%">
      <p align="center"><sub>Real outputs from all five models &middot; <code>conf=0.5, iou=0.45</code></sub></p>
    </td>
    <td width="52%" valign="top">

```python
import cv2
import odii

# device="auto": CUDA, then MPS, then CPU
det = odii.load("yolov7", weights="weights/yolov7.pt")

# Accepts a file path, BGR ndarray, or PIL image
image = cv2.imread("tests/images/test_image.jpg")
dets = det(image)

print(dets.labels())
# ['car', 'dog', 'suitcase', 'person']

print(dets.xyxy)
# float32 (N, 4) in original-image pixels

dets.save(image, "out.jpg")
```

<sub>Walk through the full API with runnable cells in <a href="examples/usage_examples.ipynb"><code>examples/usage_examples.ipynb</code></a>.</sub>

</td>
  </tr>
</table>

| Upstream parity | Swappable stages | Explicit weights |
| :--- | :--- | :--- |
| Each model keeps the pre- and post-processing and coordinate rounding of its original repo. | `Preprocessor → ModelStage → Postprocessor` with format-tag checks on build and swap. | No hidden downloads — pass `weights=`. Darknet `.cfg` and YOLOX exp files ship in-package. |

## Install

`odii` is not published on PyPI yet. Install the PyTorch build for your machine first (see [pytorch.org](https://pytorch.org/get-started/locally/)), then install from GitHub:

```bash
pip install "odii[torch] @ git+https://github.com/GirinChutia/Object-Detection-Inference-Interface.git"
```

Or clone and install locally:

```bash
git clone https://github.com/GirinChutia/Object-Detection-Inference-Interface.git
cd Object-Detection-Inference-Interface
pip install ".[torch]"   # or `pip install -e ".[torch]"` for an editable install
```

Needs **Python 3.10+**. Running `.pt`, `.pth` or darknet weights needs **torch 2.1+** (the `torch` extra); exported ONNX bundles run without it (the `onnx` extra).

<details>
<summary><strong>Optional extras</strong></summary>

| Extra | Purpose | Local install | GitHub install |
| :--- | :--- | :--- | :--- |
| `torch` | Run PyTorch models | `pip install ".[torch]"` | `pip install "odii[torch] @ git+https://github.com/GirinChutia/Object-Detection-Inference-Interface.git"` |
| `onnx` | Run exported ONNX bundles | `pip install ".[onnx]"` | `pip install "odii[onnx] @ git+https://github.com/GirinChutia/Object-Detection-Inference-Interface.git"` |
| `export` | `odii export` | `pip install ".[export]"` | `pip install "odii[export] @ git+https://github.com/GirinChutia/Object-Detection-Inference-Interface.git"` |
| `supervision` | `Detections.to_supervision()` | `pip install ".[supervision]"` | `pip install "odii[supervision] @ git+https://github.com/GirinChutia/Object-Detection-Inference-Interface.git"` |
| `plot` | Deprecated `plot_results` | `pip install ".[plot]"` | `pip install "odii[plot] @ git+https://github.com/GirinChutia/Object-Detection-Inference-Interface.git"` |

</details>

ODII does not download checkpoints. Grab the COCO weights for the model you want below and pass the path via `weights=`.

## Models

| Name | Weights | Input | Boxes | NMS | Checkpoints | License |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| `yolox-s` `-m` `-l` `-x` | `.pth` | 640 | float | class-agnostic | [YOLOX releases](https://github.com/Megvii-BaseDetection/YOLOX#benchmark) | Apache-2.0 |
| `yolov3` | `.weights` | 416 | int | per class | [yolov3.weights](https://pjreddie.com/media/files/yolov3.weights) | GPL-3.0 |
| `yolov4` | `.weights` | 608 (cfg) | int | per class | [Darknet](https://github.com/AlexeyAB/darknet#pre-trained-models) | Apache-2.0 |
| `yolov6` `-n` `-s` `-m` `-l` | `.pt` | 640 | int | per class | [YOLOv6 releases](https://github.com/meituan/YOLOv6#benchmark) | GPL-3.0 |
| `yolov7` | `.pt` | 640 | int | class-agnostic | [YOLOv7 releases](https://github.com/WongKinYiu/yolov7#performance) | GPL-3.0 |

> Legacy aliases (`yolox_s`, `yolov6s`, …) still work. Default thresholds are `conf=0.5, iou=0.45` for every model.
> **Boxes** notes how each upstream project rounds coordinates; ODII preserves that behaviour and returns `float32` either way. Run `odii models` to print the table directly from the registry.

> [!NOTE]
> **Devices.** All five models are tested on **CPU** and **Apple Silicon (MPS)**. Any torch device string is accepted and CUDA-only calls were removed from the inference path, but **CUDA has not been tested**. MPS results can differ from CPU by ~1 px and ~`1e-3` in score.

## How it works

<p align="center">
  <img src="assets/pipeline.svg" alt="image, Preprocessor, ModelStage, Postprocessor, Detections; PreprocessMeta passes from the preprocessor to the postprocessor" width="100%">
</p>

The preprocessor records what it did to the image (original size, scale, padding) in a `PreprocessMeta`; the postprocessor uses it to map boxes back to original-image pixels.

Stages carry format tags such as `yolo_xywh_obj_cls`. `Pipeline` verifies tags when building or swapping a stage — a mismatch raises a `ValueError` naming both sides:

```text
_V7Stage produces `yolo_xywh_obj_cls` but `NeedsDarknet` expects `darknet_boxes_confs`
```

On failure the pipeline keeps its previous stage. Swapping a compatible stage just works:

```python
from odii.models.yolov7 import Yolov7Preprocessor

det.pre = Yolov7Preprocessor(size=1280)
```

## Working with results

<table>
  <tr>
    <td width="50%" valign="top">

```python
dets.xyxy                  # (N, 4) float32
dets.scores                # (N,)   float32
dets.class_ids             # (N,)   int
dets.labels()              # list of class names

dets[dets.scores > 0.8]    # boolean mask, slicing
len(dets)
dets.to_dict()             # JSON-serialisable
dets.plot(image)           # copy of BGR image
```

Passing a list of inputs returns a list of `Detections`: `det([path_a, array_b, pil_c])`.

</td>
    <td width="50%" valign="top">
      <img src="assets/conf-sweep.gif" alt="YOLOv7 confidence threshold sweep from 0.20 to 0.80 on crowded_474028.jpg" width="100%">
      <p align="center"><sub><code>det(image, conf=...)</code> &middot; live threshold sweep on <code>crowded_474028.jpg</code></sub></p>
    </td>
  </tr>
</table>

## Pre-processing hooks and filters

Pass these to `odii.load(...)`. Coordinates are always original-image pixels.

```python
from odii.pre import InputQualityGate, ROICrop, Windowing
from odii.post import SizeFilter, ZoneFilter

det = odii.load(
    "yolov7",
    weights="weights/yolov7.pt",
    pre_hooks=[ROICrop((60, 20, 880, 610))],
    quality_gate=InputQualityGate(min_blur=20.0),       # flags poor inputs in dets.meta["quality"]
    post_filters=[ZoneFilter([[(0, 0), (450, 0), (450, 613), (0, 613)]]), SizeFilter(min_area=500)],
    conf={"person": 0.6, "car": 0.4},                   # per-class thresholds
)
```

16-bit images (X-ray, thermal, depth) need `Windowing()` in `pre_hooks` to map them to 8 bits. Without it, a 16-bit file raises an error.

## Tiling, TTA and ensembles

Each wrapper is called like the detector it wraps, and they can be nested.

```python
tiled = odii.tiled(det, tile_size=640, overlap=0.2)            # small objects in large images
tta = odii.tta(det, flips=("h",), scales=(1.0, 1.5))           # flips and input sizes
both = odii.ensemble([det, odii.load("yolox-s", weights="weights/yolox_s.pth")])
```

- **`scales`** changes the network's input size. Models with a fixed input size, such as fixed-size ONNX bundles, raise an error.
- **Hooks and filters:** when a pipeline has an ROI crop, a zone or size filter, or a custom hook, TTA and tiling apply all its hooks and filters once to the whole image. Ensemble members wrapped this way must share the same hooks and filters.
- **Ensembles** match classes by name. A model that doesn't know a class doesn't lower that class's score.

## Video and streams

```python
from odii.io import stream

for frame in stream(det, "clip.mp4"):      # also a folder, glob, camera index, RTSP or HTTP URL
    print(frame.index, frame.detections.labels())
```

For live sources, `drop_frames=True` skips stale frames. Dropped connections are retried up to `max_reconnects` times. `odii.io` also has `export_yolo_dir`, `export_coco_json` and `export_csv`.

## ONNX export and serving

```bash
odii export yolox-s --weights weights/yolox_s.pth --out bundle/ --verify-image tests/images/test_image.jpg
odii serve bundle/ --port 8080
curl --data-binary @tests/images/test_image.jpg "http://127.0.0.1:8080/predict?conf=0.5"
```

A bundle holds `model.onnx` and `odii.json`. Load it with `odii.load("bundle/")`; it needs only the `onnx` extra, not PyTorch. Export compares the ONNX model with the PyTorch one and writes nothing if they disagree. Use `--verify-image` with a real photo so there are detections to compare. YOLOv6 and YOLOv7 also need `--fixed-size`.

On macOS, bundles use CoreML when it is available, which can shift results slightly. For the closest match to PyTorch, use `odii.load("bundle/", providers=["CPUExecutionProvider"])`.

The server also has `GET /health` and `GET /info`, and `/predict?annotate=1` returns a JPEG. PyTorch models handle one request at a time; ONNX bundles run up to `--max-concurrency`.

> [!IMPORTANT]
> `odii serve` listens on `127.0.0.1` by default. In a container, or to accept remote clients, pass `--host 0.0.0.0`. The server has no authentication, so put it behind a proxy or firewall.

## Comparing and benchmarking

```bash
odii diff yolox-s bundle/ tests/images --baseline-weights weights/yolox_s.pth --report diff.html --assert-no-regression
odii bench yolox-s --weights weights/yolox_s.pth --image tests/images/test_image.jpg --batch-sizes 1,4
```

`diff` matches detections by class name and box overlap; with `--assert-no-regression` it exits 1 when the candidate is worse. To compare a candidate on live traffic, `odii.shadow(primary, candidate, log_dir="shadow/")` returns the primary's results and logs differences in the background.

## Command line

```bash
odii models
odii predict yolov7 tests/images/test_image.jpg --weights weights/yolov7.pt --conf 0.5 --save out.jpg
odii predict yolov7 tests/images/test_image.jpg --weights weights/yolov7.pt --json
```

`odii export`, `serve`, `diff` and `bench` are covered above. Run `odii <command> --help` for all options.

<details>
<summary><strong>Sample <code>--json</code> output</strong></summary>

```json
{"boxes": [[74.0, 11.0, 900.0, 613.0], [77.0, 149.0, 245.0, 361.0], [560.0, 359.0, 737.0, 565.0], [139.0, 38.0, 414.0, 610.0]], "scores": [0.8257259130477905, 0.8446125388145447, 0.8616957664489746, 0.9366706013679504], "class_ids": [2, 16, 28, 0], "class_names": ["car", "dog", "suitcase", "person"]}
```

</details>

## Your own models

- **Custom-trained YOLO checkpoints.** For YOLOv6 and YOLOv7, pass `class_names=` (a list or `.names` file); its length is validated against the checkpoint. YOLOv3 and YOLOv4 accept `config="my.cfg"`, YOLOX accepts `exp="my_exp.py"`. Without names on a non-COCO model, ODII warns and falls back to `class_0`, `class_1`, …
- **Any PyTorch detector.** Wrap an `nn.Module` in a `Pipeline`, reuse built-in stages or write your own, register it with `odii.register`, and optionally expose it through the `odii.models` entry point. See [docs/custom-models.md](docs/custom-models.md) for a complete example whose code blocks are executed by the test suite.

> [!WARNING]
> **Checkpoints are pickles.** Loading a PyTorch checkpoint runs code stored in the file. YOLOv6 and YOLOv7 checkpoints are whole-model pickles, so ODII loads them with `weights_only=False`. Only load files from sources you trust.

## Development

```bash
pip install -e ".[dev]"
pytest                                    # fast tests, no weights needed
ODII_WEIGHTS_DIR=~/weights pytest         # adds parity tests against tests/baselines
```

The baselines in `tests/baselines/*.json` record the 0.1 implementation's CPU output (`scripts/capture_baselines.py`; torch 2.2.2, OpenCV 4.9) across three images at two thresholds. Parity tests are skipped when your OpenCV minor version differs from the baseline, because `cv2.resize` output changes between versions.

## License

GPL-3.0 — see [LICENSE](LICENSE). Inference code from the original projects is vendored under `src/odii/_vendor/`, each with its own license file:

| Project | Vendored path | License |
| :--- | :--- | :--- |
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | `src/odii/_vendor/yolox` | Apache-2.0 |
| [PyTorch-YOLOv3](https://github.com/eriklindernoren/PyTorch-YOLOv3) | `src/odii/_vendor/yolov3` | GPL-3.0 |
| [pytorch-YOLOv4](https://github.com/Tianxiaomo/pytorch-YOLOv4) | `src/odii/_vendor/yolov4` | Apache-2.0 |
| [YOLOv6](https://github.com/meituan/YOLOv6) | `src/odii/_vendor/yolov6` | GPL-3.0 |
| [YOLOv7](https://github.com/WongKinYiu/yolov7) | `src/odii/_vendor/yolov7` | GPL-3.0 |
