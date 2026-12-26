# Plug in your own model

This guide is for networks that ODII doesn't know. If you trained a YOLO, RF-DETR, D-FINE, or Faster R-CNN model,
see [Use your trained model](trained-models.md).

Every detector in ODII is a `Pipeline` of three stages: preprocess, model, and postprocess. You
can put your own PyTorch model in one and reuse the built-in stages around it.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/how-it-works.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/how-it-works-light.svg">
    <img src="../assets/how-it-works-light.svg" alt="A photo, video, or stream passes through preprocess, model, and postprocess stages and returns detections. Tiling, TTA, and ensembles are optional wrappers. One detector supports track, evaluate, diff, export, and shadow." width="100%">
  </picture>
</p>

Run the Python blocks in order; each one builds on the last. They need PyTorch, so from a clone of
the repository, run `pip install -e ".[torch]"`.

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

A stage can declare format tags. `Pipeline` checks that each stage's output tag matches the next
stage's input tag, both when you build the pipeline and when you swap a stage later. It doesn't
check stages without tags.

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

Subclass `Postprocessor` and return `Detections`. The `meta` argument is a `PreprocessMeta` that
records the original size, input size, resize ratio, and padding, so you can map boxes back to the
original image. To replace the other stages, subclass `Preprocessor` or `ModelStage`.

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

## 4. Register the model to load it by name

After `odii.register`, your model works with `odii.load` and shows up in `odii.list_models()`.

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

## 5. Ship the model as an add-on package

To make the name work in the `odii` command too, or to share the model, put the factory in a
package and expose it through the `odii.models` entry-point group. ODII finds it in any
environment where the package is installed.

```toml
# your package's pyproject.toml
[project.entry-points."odii.models"]
my-detector = "my_package.odii_plugin:build_my_detector"
```

## Notes

- Boxes are `float32`, and ODII doesn't round them.
- In your factory, load weights with `map_location="cpu"`. `Pipeline` then moves the model to the
  chosen device, so one file works on CUDA, Apple silicon (MPS), and the CPU.
- Keep `weights_only=True` in `torch.load`, so that a checkpoint can't run code when it loads.
