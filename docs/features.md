# Features

Every example assumes a loaded detector and an image:

```python
import cv2
import odii

det = odii.load("yolox-s", weights="weights/yolox_s.pth")
image = cv2.imread("tests/images/test_image.jpg")
dets = det(image)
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

Pass a list of images to get a list of `Detections`.

</td>
    <td width="50%" valign="top">
      <img src="../assets/conf-sweep.gif" alt="YOLOv7 confidence threshold sweep from 0.20 to 0.80 on crowded_474028.jpg" width="100%">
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
    trust=True,  # YOLOv7 is a pickled checkpoint; use only files you trust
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

When a tile border cuts through an object, `odii.tiled` drops the partial box if another pass sees the whole object. To keep every box, pass `drop_cut_boxes=False`. An object larger than the tile overlap can still come back in pieces if you also set `full_image=False`.

If a pipeline has an ROI crop, a zone or size filter, or a custom hook, tiling and TTA apply all its hooks and filters once, to the whole image. To wrap an ensemble, give its members the same hooks and filters.

Ensembles match classes by name. A model that doesn't know a class has no effect on that class's score.

### Test-time augmentation

A detector can miss an object in a photo and find it in the mirrored or enlarged version. `odii.tta` runs those versions, maps every box back to the original photo, and merges the boxes that overlap.

| Option | Default | What it does |
| :--- | :--- | :--- |
| `flips` | `("h",)` | Adds mirrored passes: `"h"` for left-right, `"v"` for upside down |
| `scales` | `(1.0,)` | Runs at other input sizes. Values above 1 can help with small objects |
| `merge` | `"wbf"` | Averages overlapping boxes. `"nms"`, `"soft_nms"`, and `"diou_nms"` also work |

ODII runs the original and each flip at every scale, so `flips=("h",)` with `scales=(1.0, 1.5)` makes four passes. The table shows median CPU times on an Apple silicon Mac, relative to one plain pass, for YOLOX-s and YOLOv7 on three test photos:

| Setting | Passes | Time |
| :--- | ---: | ---: |
| `odii.tta(det)` | 2 | about 2 times |
| `odii.tta(det, scales=(1.0, 1.5))` | 4 | 6 to 8 times |

With the default merge, a box that only some passes find gets a lower score, so TTA can remove doubtful boxes as well as add missed ones. On those photos, the number of objects changed by two at most. Try it on your own images before you pay for the extra time.

`dets.disagreement` has one value per box, from 0 to 1. It rises when passes miss the box or place it differently. In [our tests on COCO](evaluation.md#results), a low score was a better sign of a wrong box than high disagreement, so check both on your own images. To pull out boxes for a person to check:

```python
dets = tta(image, conf=0.25)
doubtful = dets.uncertain(low=0.25, high=0.6, max_disagreement=0.3)
```

Use `"v"` only when upside-down objects are normal, as in aerial or microscope images. `scales` raises an error for models with a fixed input size, such as fixed-size ONNX bundles.

## Video and streams

```python
from odii.io import stream

for frame in stream(det, "clip.mp4"):      # also a folder, glob, camera index, RTSP or HTTP URL
    print(frame.index, frame.detections.labels())
```

For live sources, set `drop_frames=True` to skip stale frames. ODII retries a dropped connection up to `max_reconnects` times.

To save results, use `export_yolo_dir`, `export_coco_json`, or `export_csv` from `odii.io`.

To see these features on real images, open notebooks [3](../examples/03_small_and_hard_objects.ipynb), [4](../examples/04_pipeline_controls.ipynb), and [5](../examples/05_video_and_streams.ipynb).
