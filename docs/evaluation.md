# Evaluation

Evaluation measures how often a detector is right on images you have labelled. It reports mAP, the errors that cost the most accuracy, and precision and recall at the confidence you deploy with. It also compares two models on the same images, and checks whether TTA, tiling, or an ensemble helps.

## Install

```bash
pip install "odii[torch,eval] @ git+https://github.com/GirinChutia/Object-Detection-Inference-Interface.git"
```

From a clone, run `pip install -e ".[torch,eval]"`. The `eval` extra adds hotcoco, which computes the metrics. The evaluator does not need PyTorch, but the detector you test may.

## Quick start

Python:

```python
import odii

det = odii.load("yolox-s", weights="weights/yolox_s.pth")
report = odii.evaluate(det, "data.yaml")   # or a COCO .json

print(report.map50)          # AP50 as a fraction, from 0 to 1
print(report.to_markdown())  # the full report
```

Command line:

```bash
odii eval yolox-s data.yaml --weights weights/yolox_s.pth
odii eval yolox-s instances.json --images val/ --weights weights/yolox_s.pth --json --out runs/yolox-s.json
```

The markdown report goes to stdout. `--json` prints JSON instead, and `--out` writes the JSON to a file. Run `odii eval --help` to see every option.

## Dataset formats

- **COCO JSON.** A file with `images`, `annotations`, and `categories`. The image files are looked up in the folder given by `--images` (or `images_dir` in Python). Without that, the evaluator uses the folder of the JSON. If a file is missing, the run stops and names the first one.
- **YOLO `data.yaml`.** Needs `names` and a `val` entry. The entry can be a folder or a `.txt` file that lists image paths. Labels are read from the matching `labels` folder: `images/val/a.jpg` uses `labels/val/a.txt`. An image with no label file counts as having no objects. Each line is `class cx cy w h`, with values as fractions of the image size. Polygon lines are turned into boxes.
- **Dataset folder.** Pass a folder that holds exactly one of `data.yaml`, `data.yml`, or `dataset.yaml`.

To evaluate another YOLO split in Python, load the dataset first: `odii.evaluate(det, odii.load_dataset("data.yaml", split="test"))`. The command line takes `--split test`.

Each image must decode at the width and height the dataset states. A mismatch stops the run, because the boxes would not line up with the pixels.

## Read the report

The headline table has these rows:

- **AP.** The mean average precision over classes and over IoU thresholds from 0.50 to 0.95. This is the COCO definition.
- **AP50 and AP75.** The same average at IoU 0.50 and at IoU 0.75. AP50 forgives loose boxes, and AP75 does not.
- **APs, APm, APl.** AP for small, medium, and large objects, by area. The COCO cut-offs are 32 by 32 and 96 by 96 pixels, by box area.
- **AR100.** Average recall with at most 100 detections per image.

The markdown shows these as numbers from 0 to 100. `report.map` and `report.map50` are fractions from 0 to 1.

**Operating point.** AP ranks every detection, so it does not show what happens at the threshold you deploy with. The operating point table gives precision, recall, and F1 at `--operating-conf` (default 0.5), with the TP, FP, and FN counts. A precision of `n/a` means no detection reached the operating confidence. In the worst-classes table, it means that class had none.

**Error table.** This splits the misses and false positives into types, using TIDE. Each row gives the AP50 points you would gain by fixing that type alone, and how many there are. A high count for poor box position means the boxes are off, not the classes. A high count for missed objects points at recall.

**Worst 10 classes.** The classes with the lowest AP. Classes with no ground truth are left out.

**Disagreement.** Shown only when every image with detections has a disagreement value for each box. See [Check TTA, tiling, and ensembles](#check-tta-tiling-and-ensembles).

**Missing classes and dropped detections.** A dataset class with no matching detector class counts as zero AP, and the report lists it. Detections of a class the dataset does not have are dropped, and the report counts them.

## Why the defaults differ from normal use

`odii predict` uses a confidence of 0.5 and an NMS IoU of 0.45. Evaluation uses a confidence of 0.001 and an NMS IoU of 0.65 by default, and that is deliberate.

AP needs the whole precision and recall curve. A low confidence threshold keeps the low-score detections that sit at the end of that curve. A threshold of 0.5 can only lower AP compared with 0.001. The 0.65 NMS threshold keeps more overlapping boxes, so NMS does not remove a correct box just because it overlaps a neighbour.

For the precision and recall you would see in use, set `--operating-conf` to your threshold. The rest of the report still uses the low threshold for AP.

## Class names

Detector classes are matched to dataset classes by name, never by index. The evaluator tries these in order:

1. `class_map`, if you give one.
2. Exact names.
3. Names that ignore case, spaces, `_`, and `-`.
4. Old VOC and COCO spellings, such as airplane and aeroplane, couch and sofa, motorbike and motorcycle, and tv and tvmonitor.

If one detector name matches more than one dataset class, the run stops. If no detector name matches any dataset class, the run stops too.

When names do not match, pass `class_map` from detector names to dataset names:

```python
report = odii.evaluate(
    det,
    "data.yaml",
    class_map={"automobile": "car", "bike": "bicycle"},
)
```

A `class_map` key must be a detector class, and its value must be a dataset class.

## Compare two models

Save the predictions of the first model, then score the second model against them. Both runs must use the same dataset. On the command line, the saved file is checked before the model runs, so a wrong file fails at once.

```python
old = odii.evaluate(old_det, "data.yaml")
old.save_predictions("runs/old.json")

new = odii.evaluate(new_det, "data.yaml")
comparison = new.compare(old)                       # new minus old
print(comparison.to_markdown())
comparison.assert_no_regression(max_ap_drop=0.01)   # 0.01 is 1 AP point
```

In a separate session, load the saved file with `odii.evaluate_predictions("runs/old.json", "data.yaml")`.

On the command line:

```bash
odii eval yolox-s data.yaml --weights weights/yolox_s.pth --save-predictions runs/old.json
odii eval yolox-m data.yaml --weights weights/yolox_m.pth --baseline-predictions runs/old.json --max-ap-drop 1
```

`--max-ap-drop` is in AP points on the same 0 to 100 scale as the report. `1` means one point. The command exits with status 1 if AP drops by more than that.

The comparison table gives each difference with a 95% interval. The interval comes from a bootstrap: the images are resampled many times, and the spread of the difference sets its width. If the interval for AP includes 0, the report says there is no clear difference.

The bootstrap treats images as independent. That holds for a folder of separate photos. It does not hold for video, because frames from one clip look alike. The interval is then too narrow, so use it as a rough guide for video only.

## Check TTA, tiling, and ensembles

TTA, tiling, and ensembles can tell you how much their passes disagree about each box. Evaluation uses that value to ask a simple question: does a high disagreement point at the wrong boxes?

```python
tta = odii.tta(det, flips=("h",), scales=(1.0, 1.5))
report = odii.evaluate(tta, "data.yaml")
print(report.disagreement)
```

The disagreement section compares two numbers, both measured on the boxes kept at the operating confidence:

- **AUROC for disagreement.** The chance that a random wrong box has a higher disagreement than a random right box.
- **AUROC for confidence.** The same chance, using `1 - score` as the ranking value.

An AUROC of 0.5 is a coin flip, and 1.0 is perfect. Compare the two numbers. If disagreement does not beat plain confidence, use the score to pick boxes for review. TTA or tiling can still be worth it for accuracy: check the AP for that.

On the command line, `--enhancer tta` or `--enhancer tiled` evaluates the wrapped detector.

## Limits

- **Boxes only.** There are no masks, keypoints, or segmentation metrics.
- **Images are independent.** The interval in a comparison assumes this. It is too narrow for video.
- **Speed.** `ms/image` times the detector call only, including the pre and postprocessing inside it. Reading images is not counted. Compare speeds only on the same machine and settings.
- **Subsets.** `--limit` picks random images with a fixed seed, so the same limit gives the same images. Use the same limit for a saved file and for the run you compare with it.

## Results

These runs use 500 random images from COCO val2017 and the default settings. They show what the report can tell you. They are not a benchmark, and your images can behave differently.

| Detector | AP | Small objects | Large objects | AP change from YOLOX-s (95% interval) |
| :--- | ---: | ---: | ---: | :--- |
| YOLOX-s | 42.5 | 24.1 | 61.5 | |
| YOLOX-s, 416-pixel tiles | 43.1 | 31.1 | 56.8 | +0.5 (-0.5 to +1.7), no clear difference |
| YOLOX-s, 416-pixel tiles, `drop_cut_boxes=False` | 39.0 | 30.6 | 51.3 | |
| YOLOX-s, TTA with a mirrored pass | 43.6 | 24.9 | 62.6 | +1.1 (+0.6 to +1.8) |

- **Tiling** found more small objects and lost accuracy on large ones. COCO images are about 640 pixels wide, so expect a different balance on large images.
- **RF-DETR and D-FINE** gained from both. RF-DETR nano went from 50.3 to 53.2 with tiles and 51.4 with TTA. D-FINE nano went from 45.1 to 47.0 and 46.0. All four gains are clear of zero.
- **Ensembles** beat their best member. YOLOX-s with YOLOv6-s scored 47.5, against 46.4 for YOLOv6-s alone. RF-DETR nano with D-FINE small scored 53.8, against 50.5.
- **Dropping cut boxes** (the default) added 4.1 AP to tiling, with an interval of +3.3 to +4.6.
- **Disagreement** was a weaker sign of a wrong box than the plain score:

| Detector | AUROC, disagreement | AUROC, confidence |
| :--- | ---: | ---: |
| TTA with a mirrored pass | 0.60 | 0.81 |
| 416-pixel tiles | 0.63 | 0.77 |
| YOLOX-s and YOLOv6-s ensemble | 0.58 | 0.81 |

The merged score already drops when TTA or ensemble passes miss a box, so disagreement repeats much of the same information.
