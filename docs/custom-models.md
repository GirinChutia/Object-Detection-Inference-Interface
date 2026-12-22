# Plug in your own model

Every detector in ODII is a `Pipeline` of three stages: **preprocess → model → postprocess**.
Built-in models are ready-made pipelines; your own PyTorch model can use the same machinery.
All code blocks below run as-is (they are executed by `tests/test_docs.py`).
They need PyTorch: `pip install -e ".[torch]"` from a clone of the repository.

## 1. Wrap an `nn.Module` and reuse built-in stages

```python
import numpy as np
import torch
import odii
from odii import Pipeline
from odii.pre import Letterbox
from odii.post import YoloNMS


class MyDetector(torch.nn.Module):
    """Stand-in for your network. Output: (1, N, 5 + num_classes) rows of
    [cx, cy, w, h, objectness, class scores...] in input-image pixels."""

    def forward(self, x):
        out = torch.zeros(1, 2, 7)
        out[0, 0] = torch.tensor([320.0, 320.0, 200.0, 100.0, 0.9, 0.8, 0.1])
        out[0, 1] = torch.tensor([322.0, 320.0, 198.0, 98.0, 0.9, 0.7, 0.1])  # duplicate
        return out


det = Pipeline(
    pre=Letterbox(size=640, stride=32),
    model=MyDetector(),                       # any nn.Module
    post=YoloNMS(agnostic=True),
    class_names=["cat", "dog"],
    device="cpu",
    model_output_format="yolo_xywh_obj_cls",  # optional: enables the compatibility check
)

image = np.zeros((480, 640, 3), dtype=np.uint8)   # BGR ndarray; a path or PIL image also works
dets = det(image, conf=0.5, iou=0.45)
print(len(dets), dets.labels(), dets.xyxy)
assert len(dets) == 1 and dets.labels() == ["cat"]
```

`Pipeline` wraps a plain `nn.Module` in a default `ModelStage` (`.eval()`, `.to(device)`,
`torch.inference_mode()`). `dets.xyxy` is in original-image pixel coordinates.

## 2. Format tags catch mismatched stages

Stages may declare a format tag; `Pipeline` checks that each stage's output tag matches the next
stage's input tag, and swapping a stage on a loaded pipeline goes through the same check.
Untagged stages skip the check.

```python
from odii.stages import Postprocessor


class NeedsDarknet(Postprocessor):
    input_format = "darknet_boxes_confs"


try:
    det.post = NeedsDarknet()
except ValueError as e:
    print(e)
assert isinstance(det.post, YoloNMS)   # the bad swap was rolled back
```

## 3. Write your own postprocessor

Subclass `Preprocessor`, `ModelStage` or `Postprocessor`. `PreprocessMeta` tells the
postprocessor what preprocessing did (original size, input size, ratio, padding).

```python
from odii import Detections


class TopOne(Postprocessor):
    input_format = "yolo_xywh_obj_cls"

    def __call__(self, raw, meta, conf, iou):
        row = raw[0, 0]
        cx, cy, w, h = (float(v) for v in row[:4])
        px, py = meta.pad
        r = meta.ratio[0]
        box = [(cx - w / 2 - px) / r, (cy - h / 2 - py) / r, (cx + w / 2 - px) / r, (cy + h / 2 - py) / r]
        return Detections([box], [float(row[4] * row[5:].max())], [int(row[5:].argmax())])


det.post = TopOne()
print(det(image).to_dict())
```

## 4. Register it, so `odii.load`, `odii models` and `odii predict` work

```python
def build_my_detector(weights=None, device="auto", class_names=None, **kwargs):
    model = MyDetector()
    if weights:
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return Pipeline(Letterbox(640), model, YoloNMS(agnostic=True),
                    class_names=class_names or ["cat", "dog"], device=device,
                    model_output_format="yolo_xywh_obj_cls")


odii.register("my-detector", build_my_detector, family="custom", input_size=640)
det2 = odii.load("my-detector", device="cpu")
assert len(det2(image)) == 1
assert any(m["name"] == "my-detector" for m in odii.list_models())
```

## 5. Ship it as an add-on package

A third-party package can add models just by being installed: expose the factory through the
`odii.models` entry-point group. ODII discovers it the first time models are listed or loaded.

```toml
# your package's pyproject.toml
[project.entry-points."odii.models"]
my-detector = "my_package.odii_plugin:build_my_detector"
```

## Notes

- Boxes from reusable stages are float; the built-in postprocessors round or truncate exactly as
  their upstream projects do (see [Built-in models](models.md)).
- Checkpoints are loaded with `map_location="cpu"` and then moved to the device, so the same
  weights work on CUDA, Apple Silicon (MPS) and CPU.
- ODII loads checkpoints in PyTorch's safe mode and refuses pickled ones. YOLOv6 and YOLOv7 files are
  pickled, so they need `trust=True` (or `--trust`), which lets the file run code. Only use it for
  files you trust.
