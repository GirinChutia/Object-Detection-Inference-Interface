# Features

Every example assumes a loaded detector and an image. The paths are those of a clone of the repository, so put your own photo and weights in their place:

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
dets.to_dict()             # JSON-serializable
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
    weights="weights/v7.pt",
    pre_hooks=[ROICrop((60, 20, 880, 610))],
    quality_gate=InputQualityGate(min_blur=20.0),       # flags poor inputs in dets.meta["quality"]
    post_filters=[ZoneFilter([[(0, 0), (450, 0), (450, 613), (0, 613)]]), SizeFilter(min_area=500)],
    conf={"person": 0.6, "car": 0.4},                   # per-class thresholds
)
```

To run a 16-bit image, such as an X-ray or a depth map, add `Windowing()` to `pre_hooks`. ODII raises an error if you leave it out.

## Tiling, test-time augmentation, and ensembles

A detector resizes a large photo to its input size, which can lose small objects. Tiling runs the detector on overlapping crops closer to full resolution and merges the results.

<p align="center">
  <img src="../assets/small-objects.webp" alt="The same view of Shibuya Crossing twice. One pass gives 2 detections. Tiling gives 91, with boxes around people and vehicles." width="100%">
  <br><sub>RF-DETR small, <code>conf=0.25</code>, <code>tile_size=416</code>. Yellow boxes mark people, blue mark vehicles, and white mark other classes. Photo: David Kernan, <a href="../examples/images/SOURCES.md">CC BY 4.0</a></sub>
</p>

Call a wrapped detector the same way as the original. You can nest wrappers.

```python
tiled = odii.tiled(det, tile_size=640, overlap=0.2)            # small objects in large images
tta = odii.tta(det, flips=("h",), scales=(1.0, 1.5))           # flips and input sizes
both = odii.ensemble([det, odii.load("yolox-s", weights="weights/yolox_s.pth")])
```

When a tile border cuts through an object, `odii.tiled` drops the partial box if another pass sees the whole object. To keep every box, pass `drop_cut_boxes=False`. An object larger than the tile overlap can still come back in pieces if you also set `full_image=False`.

If a pipeline has an ROI crop, a zone or size filter, or a custom hook, tiling and TTA apply all its hooks and filters once, to the whole image. To wrap an ensemble, give its members the same hooks and filters.

Ensembles match classes by name. A model that doesn't know a class has no effect on that class's score.

By default, all three merge boxes at the same `iou` that a model uses for its own NMS. Pass `merge_iou` to set the merge overlap separately (`soft_nms` has no overlap threshold, so neither setting changes it), and give `odii.ensemble` one number per model in `weights` to make some count more with `wbf`. The [guide to combining models](combining-models.md) helps you choose both.

In ODII Studio, load two or more models, open **Combine models** on the Inspect tab, and select the models to add to the active one. **Match overlap** and the model weights set `merge_iou` and `weights`. Studio applies your ROI, zone, and filters to every model, and **Code** gives the matching Python. The Compare, Track, and Bench tabs don't combine models.

### Test-time augmentation

A detector can miss an object in a photo and find it in the mirrored or enlarged version. `odii.tta` runs those versions, maps every box back to the original photo, and merges the boxes that overlap.

| Option | Default | What it does |
| :--- | :--- | :--- |
| `flips` | `("h",)` | Adds mirrored passes: `"h"` for left-right, `"v"` for upside down |
| `scales` | `(1.0,)` | Runs at other input sizes. Values above 1 can help with small objects |
| `merge` | `"wbf"` | Averages overlapping boxes. `"nms"`, `"soft_nms"`, and `"diou_nms"` also work |

ODII runs the original and each flip at every scale, so `flips=("h",)` with `scales=(1.0, 1.5)` makes four passes. Each pass is another run of the model, and passes at larger scales take longer.

With the default merge, a box that only some passes find gets a lower score, so TTA can remove doubtful boxes as well as add missed ones. Check that TTA helps on [your own labeled images](evaluation.md#check-tta-tiling-and-ensembles) before you pay for the extra time.

`dets.disagreement` has one value per box, from 0 to 1. It rises when passes miss the box or place it differently. In [our tests on Pascal VOC](evaluation.md#results), a low score was a better sign of a wrong box than high disagreement, so compare the two on your own images. To pick out boxes for a person to check:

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

`frame.timestamp` is the frame's time in seconds, and it increases from frame to frame. For video files, including finite HTTP videos, it's the time within the video. For cameras, RTSP and live HTTP streams, it's `time.monotonic()` when ODII received the frame. It's `None` for images, folders, globs and sequences.

To save results, use `export_yolo_dir`, `export_coco_json`, or `export_csv` from `odii.io`. Each takes a list of `(source, image_shape, detections)`, where `image_shape` is `(height, width)`:

```python
from odii.io import export_coco_json

export_coco_json([("photo.jpg", image.shape[:2], dets)], "labels.json")
```

## Tracking

Tracking gives each object an ID and keeps it from frame to frame. For a step-by-step introduction with pictures, see [notebook 08](../examples/08_object_tracking.ipynb).

Tracking works on any class the detector finds, such as vehicles, animals, or the classes of [your own model](custom-models.md).

<p align="center">
  <img src="../assets/sleigh-tracking.webp" alt="Clip of a horse-drawn sleigh passing a herd of elk in the snow. The horses keep the number 8 as they cross the picture, and the driver, passengers, and elk have their own boxes." width="100%">
  <br><sub>The horses keep ID 8 as they pass behind the elk. Video: <a href="https://commons.wikimedia.org/wiki/File:Sleigh_Rides_on_the_National_Elk_Refuge.webm">USFWS Mountain-Prairie</a> (public domain)</sub>
</p>

```python
for frame in odii.track(det, "clip.mp4"):
    found = frame.detections
    for track_id, label, box in zip(found.track_ids, found.labels(), found.xyxy):
        print(frame.index, track_id, label, box)
```

`odii.track` takes the same sources as `stream` and gives the same results, with `detections.track_ids` set. It returns only boxes that belong to a track. `latency_ms` is detector time and doesn't include tracking.

For a live camera or stream, set `drop_frames=True` so that tracking stays current: `odii.track(det, 0, drop_frames=True)`. Leave it off for files. ODII reads a file much faster than it plays, so it would skip almost every frame.

Tracking works with every built-in model, custom pipelines, ONNX bundles, `odii.tiled`, `odii.tta`, and `odii.ensemble`.

### Choose a tracker

| `tracker=` | Use it for | How it matches |
| :--- | :--- | :--- |
| `"bytetrack"` (default) | General use | Box overlap |
| `"cbiou"` | Fast objects or low frame rates | Enlarges boxes before comparing them |
| `"botsort"` | Moving cameras | Like `bytetrack`, and corrects for camera motion |

### Settings

| Setting | Default | What it does |
| :--- | :--- | :--- |
| `conf` | 0.4, or 0.5 for D-FINE | Lowest score of a strong box. A new object needs `conf + 0.1` to get an ID |
| `lost_seconds` | 1 | How long to remember an object that's out of sight |
| `class_groups` | `None` | Classes that may share an ID, such as `[["car", "truck", "bus"], ["horse", "cow"]]`, or `"all"`. With `None`, each class matches only itself |

`odii.track` runs the detector at a confidence of 0.1, because weak boxes help keep an object's ID. This replaces the detector's own threshold, including per-class thresholds. An ensemble gets the 0.5 default only if all its members are D-FINE.

### Your own loop

If you read frames yourself, use `odii.Tracker`. Run the detector at `conf=0.1` and pass each frame's time in seconds:

```python
tracker = odii.Tracker("bytetrack")

cap = cv2.VideoCapture("clip.mp4")
fps = cap.get(cv2.CAP_PROP_FPS) or 30
index = 0
while True:
    ok, image = cap.read()
    if not ok:
        break
    tracked = tracker.update(det(image, conf=0.1), timestamp=index / fps, image=image)
    index += 1
cap.release()
```

For a live camera, pass `timestamp=time.monotonic()`. Only `botsort` needs `image`. Give a timestamp on every call or on none. Without timestamps, the tracker assumes 30 frames per second unless you set `fps`. Call `tracker.reset()` before a new video. `Tracker` uses `conf=0.4` for every model, so pass `conf=0.5` for D-FINE.

### Command line

```bash
odii track yolox-s clip.mp4 --weights weights/yolox_s.pth --save tracked.mp4 --json tracks.jsonl
```

`--class-group car,truck,bus` lets those classes share an ID. Repeat it for each group, or pass `--class-group all`. `--save` writes an annotated video, and `--json` writes one line per frame.

The source can also be a folder, a URL, or a camera index such as `0`. For cameras and `rtsp://` sources, ODII skips to the newest frame so that tracking stays live, and the saved video keeps real-time speed. For a live HTTP stream, add `--drop-frames` to get the same behavior. ODII rejects `--drop-frames` for local files, and you can't drop frames with a `--batch-size` above 1.

Run `odii track --help` to see every option.

### Where the IDs show up

| Output | Where to find the ID |
| :--- | :--- |
| `Detections` | `track_ids`, one integer per box |
| `plot` and `save` | `#3` before the label, and one color per ID |
| `to_dict` and `--json` | `track_ids` |
| `to_csv` and `export_csv` | `track_id` column |
| `to_coco` and `export_coco_json` | `track_id` in each annotation |
| `to_supervision` | `tracker_id` |

YOLO label files have no field for IDs, so `export_yolo_dir` leaves them out.

### What to expect

- A new object appears from its second sighting in a row. Objects in the first frame appear at once.
- An object that returns after `lost_seconds` gets a new ID.
- Trackers compare positions and ignore appearance, so IDs can swap or change when objects cross or stay hidden for long.
- If your source is slower than one frame per second, raise `lost_seconds` above the time between frames.
- The tracker needs weak boxes, so don't remove them in a custom model or filter.

By default, a track keeps to one class, so if the detector changes an object's class, the ID changes too. To prevent the change, use `class_groups` in `odii.track` or `odii.Tracker` to group the classes that your detector confuses. Each box still has the label the detector gave it in that frame.

In the first 150 frames of a mixed street video, we made one group of car, truck, bus, and train, one of bicycle and motorcycle, and one of similar animals. Vehicle IDs dropped from 24 to 17 with YOLOX-s, and from 20 to 16 with RF-DETR nano. However, an ID can jump between two grouped objects that overlap, and with `"all"`, between unrelated objects.

### Measured results

The test videos label only people, so we haven't scored accuracy on other objects yet.

We tracked pedestrians in the first 400 frames of the four MOT17 training videos with a moving camera. We used the SDP boxes that come with MOT17, set `conf=0.6`, and scored with the official TrackEval code. Higher HOTA and IDF1 are better, as are fewer ID switches. ODII doesn't include MOT17.

| Tracker | HOTA | IDF1 | ID switches |
| :--- | ---: | ---: | ---: |
| `bytetrack` | 49.5 | 59.3 | 350 |
| `cbiou` | 50.6 | 61.6 | 316 |
| `botsort` | 52.7 | 64.7 | 268 |

On videos from fixed cameras, the three trackers were close, with `cbiou` up to about 1 point lower.

`botsort` is the slowest of the three, because it estimates camera motion. We haven't measured tracking on CUDA or Linux.

To see these features on real images, open notebooks [3](../examples/03_small_and_hard_objects.ipynb), [4](../examples/04_pipeline_controls.ipynb), and [5](../examples/05_video_and_streams.ipynb).
