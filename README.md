<p align="center">
  <img src="assets/banner.svg" alt="ODII: Object Detection Inference Interface" width="100%">
</p>

<p align="center">
  <a href="https://github.com/GirinChutia/Object-Detection-Inference-Interface/actions/workflows/ci.yml"><img src="https://github.com/GirinChutia/Object-Detection-Inference-Interface/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-blue" alt="License GPL-3.0"></a>
</p>

<p align="center">
  Run any object detector in Python, whether it's your own PyTorch or ONNX model or one of the built-in ones.<br>
  ODII adds tiling, test-time augmentation, video streaming, and an HTTP server on top.
</p>

<p align="center">
  <a href="#install">Install</a> &nbsp;&middot;&nbsp;
  <a href="#how-it-works">Pipeline</a> &nbsp;&middot;&nbsp;
  <a href="#use-your-own-detector">Your own detector</a> &nbsp;&middot;&nbsp;
  <a href="#built-in-models">Built-in models</a> &nbsp;&middot;&nbsp;
  <a href="#working-with-results">API</a> &nbsp;&middot;&nbsp;
  <a href="#onnx-export-and-serving">ONNX &amp; serving</a> &nbsp;&middot;&nbsp;
  <a href="#command-line">CLI</a> &nbsp;&middot;&nbsp;
  <a href="#development">Development</a>
</p>

---

<table>
  <tr>
    <td width="48%" valign="top">
      <img src="assets/models-compare.gif" alt="The built-in models (YOLOv7, YOLOX-s, YOLOv6-s, YOLOv4, YOLOv3) running on test_image.jpg at conf=0.5, iou=0.45" width="100%">
      <p align="center"><sub>Output from the built-in models &middot; <code>conf=0.5, iou=0.45</code></sub></p>
    </td>
    <td width="52%" valign="top">

```python
import cv2
import odii

# Picks CUDA, then MPS, then CPU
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

<sub>For more, see the <a href="examples/README.md">example notebooks</a>.</sub>

</td>
  </tr>
</table>

## Install

`odii` isn't on PyPI yet. Install the PyTorch build for your machine from [pytorch.org](https://pytorch.org/get-started/locally/), then install ODII from GitHub:

```bash
pip install "odii[torch] @ git+https://github.com/GirinChutia/Object-Detection-Inference-Interface.git"
```

To work from a clone instead:

```bash
git clone https://github.com/GirinChutia/Object-Detection-Inference-Interface.git
cd Object-Detection-Inference-Interface
pip install ".[torch]"   # or `pip install -e ".[torch]"` for an editable install
```

ODII needs Python 3.10 or later. The `torch` extra (torch 2.1 or later) runs `.pt`, `.pth`, and darknet weights.

To install a different extra, replace `torch` in the command. You can combine extras, as in `odii[torch,export]`.

| Extra | Use it to |
| :--- | :--- |
| `torch` | Run PyTorch models |
| `onnx` | Run ONNX models without PyTorch |
| `export` | Export models with `odii export` |
| `supervision` | Convert results with `Detections.to_supervision()` |
| `plot` | Call the deprecated `plot_results` |

## Example notebooks

Seven notebooks in [`examples/`](examples/README.md) show ODII on real images, with their outputs saved so you can read them on GitHub.

| Notebook | What it shows |
| :--- | :--- |
| [Quickstart](examples/01_quickstart.ipynb) | Load a model, detect, and export results |
| [Models](examples/02_models.ipynb) | The built-in model families, and adding your own |
| [Small and hard objects](examples/03_small_and_hard_objects.ipynb) | Tiling, test-time augmentation, and ensembles |
| [Pipeline controls](examples/04_pipeline_controls.ipynb) | Preprocessing, quality checks, filters, and review decisions |
| [Video and streams](examples/05_video_and_streams.ipynb) | Video files, image folders, and live cameras |
| [Deploy](examples/06_deploy_onnx_and_serve.ipynb) | ONNX export, HTTP server, and command line |
| [Compare and monitor](examples/07_compare_and_monitor.ipynb) | Model diff, HTML report, shadow mode, and benchmarking |

## How it works

<p align="center">
  <img src="assets/pipeline.svg" alt="Images, video, or streams go through preprocess, model, and postprocess steps and come out as detections. Tiling, TTA, and ensembles are optional. ONNX export, an HTTP server, model comparison, testing on live traffic, and benchmarking are also included." width="100%">
</p>

Boxes always come back in original-image pixels. You can replace any of the three steps on a loaded detector. For example, this runs YOLOv7 at a larger input size:

```python
from odii.models.yolov7 import Yolov7Preprocessor

det.pre = Yolov7Preprocessor(size=1280)
```

ODII checks that the new step fits the others and raises an error if it doesn't. The [custom models guide](docs/custom-models.md) explains how the check works.

## Use your own detector

Write a postprocessor that turns your model's output into `Detections`. This example wraps Faster R-CNN from torchvision:

```python
import odii
from odii import Detections, Pipeline
from odii.pre import Letterbox
from odii.stages import Postprocessor
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn as faster_rcnn


class FasterRCNNPost(Postprocessor):
    def __call__(self, raw, meta, conf, iou):
        out = raw[0]                                      # torchvision already applied NMS
        keep = out["scores"] >= conf
        boxes = out["boxes"][keep].cpu().numpy()
        boxes = (boxes - [*meta.pad, *meta.pad]) / meta.ratio[0]   # back to original pixels
        return Detections(boxes, out["scores"][keep].cpu().numpy(), out["labels"][keep].cpu().numpy())


det = Pipeline(Letterbox(640), faster_rcnn(weights="DEFAULT"), FasterRCNNPost())
dets = det("tests/images/test_image.jpg")
tiled = odii.tiled(det)
```

Pass `class_names=[...]` to `Pipeline` to get label names.

For an ONNX model, use `OnnxStage("model.onnx")` from `odii.runtime` as the model stage; it doesn't need PyTorch. You can also skip `Pipeline`: tiling, TTA, ensembles, streaming, and `odii.diff` accept any callable that takes an image or a list of images, plus `conf` and `iou`, and returns `Detections`.

To load your detector by name in Python and on the command line, expose it from your package through the `odii.models` entry point. Within a single script, `odii.register` is enough.

`odii.export` only supports built-in pre- and postprocessors, such as `Letterbox` and `YoloNMS`. For a longer walkthrough, see the [custom models guide](docs/custom-models.md).

## Built-in models

Load a built-in model with `odii.load(name, weights=...)`. ODII doesn't download weights, so get the COCO checkpoints from the links in this table.

| Name | Weights | Input | Boxes | NMS | Checkpoints | License |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| `yolox-s` `-m` `-l` `-x` | `.pth` | 640 | float | class-agnostic | [YOLOX releases](https://github.com/Megvii-BaseDetection/YOLOX#benchmark) | Apache-2.0 |
| `yolov3` | `.weights` | 416 | int | per class | [yolov3.weights](https://pjreddie.com/media/files/yolov3.weights) | GPL-3.0 |
| `yolov4` | `.weights` | 608 (cfg) | int | per class | [Darknet](https://github.com/AlexeyAB/darknet#pre-trained-models) | Apache-2.0 |
| `yolov6` `-n` `-s` `-m` `-l` | `.pt` | 640 | int | per class | [YOLOv6 releases](https://github.com/meituan/YOLOv6#benchmark) | GPL-3.0 |
| `yolov7` | `.pt` | 640 | int | class-agnostic | [YOLOv7 releases](https://github.com/WongKinYiu/yolov7#performance) | GPL-3.0 |

Each model keeps the pre- and postprocessing of its original project, including how it rounds boxes (the **Boxes** column). ODII returns `float32` boxes either way. Every model defaults to `conf=0.5` and `iou=0.45`, and older names such as `yolox_s` still work.

All five models are tested on CPU and Apple silicon (MPS), where results can differ by about 1 pixel and 0.001 in score. CUDA is untested.

### Custom-trained checkpoints

For YOLOv6 and YOLOv7, pass `class_names=` as a list or a `.names` file. ODII checks its length against the checkpoint. YOLOv3 and YOLOv4 accept `config="my.cfg"`, and YOLOX accepts `exp="my_exp.py"`. If a non-COCO model has no names, ODII warns you and uses `class_0`, `class_1`, and so on.

> [!WARNING]
> Only load checkpoints from sources you trust. YOLOv6 and YOLOv7 checkpoints are pickled models, so loading one can run code stored in the file.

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

Pass a list of images to get a list of `Detections`.

</td>
    <td width="50%" valign="top">
      <img src="assets/conf-sweep.gif" alt="YOLOv7 confidence threshold sweep from 0.20 to 0.80 on crowded_474028.jpg" width="100%">
      <p align="center"><sub><code>det(image, conf=...)</code> &middot; confidence threshold from 0.20 to 0.80</sub></p>
    </td>
  </tr>
</table>

## Hooks and filters

Hooks change the image before the model runs, and filters drop detections afterward. Both use original-image pixels.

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

To run a 16-bit image, such as an X-ray or a depth map, add `Windowing()` to `pre_hooks`. ODII raises an error if you leave it out.

## Tiling, test-time augmentation, and ensembles

Call a wrapped detector the same way as the original. You can nest wrappers.

```python
tiled = odii.tiled(det, tile_size=640, overlap=0.2)            # small objects in large images
tta = odii.tta(det, flips=("h",), scales=(1.0, 1.5))           # flips and input sizes
both = odii.ensemble([det, odii.load("yolox-s", weights="weights/yolox_s.pth")])
```

`scales` changes the network's input size, so it raises an error for models with a fixed one, such as fixed-size ONNX bundles.

If a pipeline has an ROI crop, a zone or size filter, or a custom hook, tiling and TTA apply all its hooks and filters once, to the whole image. To wrap an ensemble, give its members the same hooks and filters.

Ensembles match classes by name. A model that doesn't know a class has no effect on that class's score.

## Video and streams

```python
from odii.io import stream

for frame in stream(det, "clip.mp4"):      # also a folder, glob, camera index, RTSP or HTTP URL
    print(frame.index, frame.detections.labels())
```

For live sources, set `drop_frames=True` to skip stale frames. ODII retries a dropped connection up to `max_reconnects` times.

To save results, use `export_yolo_dir`, `export_coco_json`, or `export_csv` from `odii.io`.

## ONNX export and serving

```bash
odii export yolox-s --weights weights/yolox_s.pth --out bundle/ --verify-image tests/images/test_image.jpg
odii serve bundle/ --port 8080
curl --data-binary @tests/images/test_image.jpg "http://127.0.0.1:8080/predict?conf=0.5"
```

The bundle contains `model.onnx` and `odii.json`. Load it with `odii.load("bundle/")`; it needs the `onnx` extra but not PyTorch.

`odii export` compares the ONNX model with the original and doesn't write the bundle if they disagree. Pass a real photo to `--verify-image` so there are detections to compare. For YOLOv6 and YOLOv7, add `--fixed-size`.

On macOS, bundles use CoreML when it's available, which can shift results slightly. To match PyTorch more closely, load the bundle with `providers=["CPUExecutionProvider"]`.

The server also responds to `GET /health` and `GET /info`. Add `annotate=1` to a `/predict` request to get a JPEG with the boxes drawn. ONNX bundles handle up to `--max-concurrency` requests at once; PyTorch models handle one.

> [!IMPORTANT]
> The server doesn't have authentication, so it only accepts local connections by default. To run it in a container or accept remote clients, pass `--host 0.0.0.0` and put it behind a proxy or firewall.

## Compare and benchmark models

```bash
odii diff yolox-s bundle/ tests/images --baseline-weights weights/yolox_s.pth --report diff.html --assert-no-regression
odii bench yolox-s --weights weights/yolox_s.pth --image tests/images/test_image.jpg --batch-sizes 1,4
```

`odii diff` matches detections by class name and box overlap. With `--assert-no-regression`, it exits with status 1 if the candidate exceeds the default error thresholds.

To compare models on live traffic, use `odii.shadow(primary, candidate, log_dir="shadow/")`. It returns the primary model's results and logs the differences in the background.

## Command line

```bash
odii models
odii predict yolov7 tests/images/test_image.jpg --weights weights/yolov7.pt --conf 0.5 --save out.jpg
odii predict yolov7 tests/images/test_image.jpg --weights weights/yolov7.pt --json
```

Run `odii <command> --help` to see every option.

<details>
<summary><strong>Sample <code>--json</code> output</strong></summary>

```json
{"boxes": [[74.0, 11.0, 900.0, 613.0], [77.0, 149.0, 245.0, 361.0], [560.0, 359.0, 737.0, 565.0], [139.0, 38.0, 414.0, 610.0]], "scores": [0.8257259130477905, 0.8446125388145447, 0.8616957664489746, 0.9366706013679504], "class_ids": [2, 16, 28, 0], "class_names": ["car", "dog", "suitcase", "person"]}
```

</details>

## Development

```bash
pip install -e ".[dev]"
pytest                                    # fast tests, no weights needed
ODII_WEIGHTS_DIR=~/weights pytest         # adds parity tests against tests/baselines
python scripts/run_notebooks.py           # runs the example notebooks (needs weights)
```

The files in `tests/baselines` record CPU output from ODII 0.1 with torch 2.2.2 and OpenCV 4.9. The parity tests skip themselves if your OpenCV minor version is different, because `cv2.resize` output changes between versions.

## License

ODII is licensed under [GPL-3.0](LICENSE). It includes inference code from these projects, each with its own license file:

| Project | Vendored path | License |
| :--- | :--- | :--- |
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | `src/odii/_vendor/yolox` | Apache-2.0 |
| [PyTorch-YOLOv3](https://github.com/eriklindernoren/PyTorch-YOLOv3) | `src/odii/_vendor/yolov3` | GPL-3.0 |
| [pytorch-YOLOv4](https://github.com/Tianxiaomo/pytorch-YOLOv4) | `src/odii/_vendor/yolov4` | Apache-2.0 |
| [YOLOv6](https://github.com/meituan/YOLOv6) | `src/odii/_vendor/yolov6` | GPL-3.0 |
| [YOLOv7](https://github.com/WongKinYiu/yolov7) | `src/odii/_vendor/yolov7` | GPL-3.0 |
