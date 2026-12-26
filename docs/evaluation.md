# Evaluation

Measure how accurate a detector is on images you've labeled. The report gives mAP, the errors that cost the most accuracy, and precision and recall at the confidence you deploy with. You can also compare two models, or check whether TTA, tiling, or an ensemble helps.

## Install

```bash
pip install "odii[torch,eval] @ git+https://github.com/GirinChutia/Object-Detection-Inference-Interface.git"
```

From a clone, run `pip install -e ".[torch,eval]"`. The `eval` extra adds hotcoco, which computes the metrics. To evaluate an ONNX model, you can replace `torch` with `onnx`.

## Quick start

In Python:

```python
import odii

det = odii.load("yolox-s", weights="weights/yolox_s.pth")
report = odii.evaluate(det, "data.yaml")   # or a COCO .json

print(report.map50)          # AP50 as a fraction, from 0 to 1
print(report.to_markdown())  # the full report
```

On the command line:

```bash
odii eval yolox-s data.yaml --weights weights/yolox_s.pth
odii eval yolox-s instances.json --images val/ --weights weights/yolox_s.pth --json --out runs/yolox-s.json
```

If you don't have labeled images yet, use `voc2007` as the dataset. ODII downloads the Pascal VOC 2007 test set (4,952 images, 430 MB) on first use and keeps it in `~/.cache/odii/datasets`:

```bash
odii eval yolox-s voc2007 --weights weights/yolox_s.pth
```

The command prints the report as markdown, or as JSON with `--json`. `--out` writes the JSON to a file. Run `odii eval --help` to see every option.

## Dataset formats

### COCO JSON

Pass a `.json` file with `images`, `annotations`, and `categories`. ODII looks for the image files in the folder given by `--images` (`images_dir` in Python), or in the folder of the JSON file if you don't give one. If a file is missing, the run stops and names the first one.

### YOLO

Pass a `data.yaml` file with `names` and a `val` entry, or a folder that holds exactly one of `data.yaml`, `data.yml`, or `dataset.yaml`. The `val` entry can be a folder or a `.txt` file that lists image paths.

ODII reads labels from the matching `labels` folder, so `images/val/a.jpg` uses `labels/val/a.txt`. Each line is `class cx cy w h`, with values as fractions of the image size. ODII turns polygon lines into boxes, and treats an image without a label file as having no objects.

To evaluate another split, pass `--split test`. In Python, load the dataset first: `odii.evaluate(det, odii.load_dataset("data.yaml", split="test"))`.

### Pascal VOC

Pass a folder that has `Annotations`, `JPEGImages`, and `ImageSets/Main`, such as `VOCdevkit/VOC2007`. ODII evaluates the `test` split if the folder has one, or `val` if it doesn't. To choose another, pass `--split`.

Objects marked "difficult" don't count for or against the detector. ODII reports COCO-style AP for every dataset format, so don't compare it with scores from the original VOC code.

### Image sizes

Each image must have the width and height that the dataset states. If they differ, the run stops, because the boxes wouldn't line up with the pixels.

## Read the report

The first table shows overall accuracy:

| Metric | Meaning |
| :--- | :--- |
| AP | Average precision over all classes and IoU thresholds from 0.50 to 0.95 (the COCO definition of mAP) |
| AP50, AP75 | The same average at one IoU threshold. AP50 accepts loose boxes, and AP75 needs close ones |
| APs, APm, APl | AP for small, medium, and large objects. The limits are box areas of 32 × 32 and 96 × 96 pixels |
| AR100 | Average recall with at most 100 detections per image |

The report prints these numbers from 0 to 100. In Python, `report.map` and `report.map50` are fractions from 0 to 1.

AP covers every confidence threshold, so it doesn't show what happens at the one you deploy with. The operating point table does: it gives precision, recall, and F1 at `--operating-conf` (default 0.5), with the counts of true positives, false positives, and false negatives. Precision is `n/a` when no detection reaches that confidence.

The error table uses TIDE to sort wrong and missed boxes by type. Each row shows how many there are, and how many AP50 points you'd gain by fixing that type alone. For example, many errors under "Poor box position" mean that the detector finds the right objects but draws the boxes in the wrong place.

The last table lists the 10 classes with the lowest AP, leaving out classes that have no labeled objects.

If a dataset class has no matching detector class, it counts as zero AP and the report names it. ODII drops detections of classes that the dataset doesn't have, and the report counts them. For TTA, tiling, and ensembles, the report can also include a [disagreement section](#check-tta-tiling-and-ensembles).

## Evaluation thresholds

`odii predict` uses a confidence of 0.5 and an NMS IoU of 0.45. Evaluation defaults to 0.001 and 0.65.

AP is computed from the whole precision and recall curve, including detections with low scores. Raising the confidence threshold cuts off the end of the curve and can only lower AP. The higher NMS threshold keeps more overlapping boxes, so NMS removes fewer correct boxes that sit close together.

To see precision and recall as you'd get them in use, leave `--conf` alone and set `--operating-conf` to your own threshold.

## Class names

ODII matches detector classes to dataset classes by name, never by index. It tries these in order:

1. `class_map`, if you give one.
2. Exact names.
3. Names that match when you ignore case, spaces, `_`, and `-`.
4. Old VOC and COCO spellings: airplane and aeroplane, couch and sofa, motorbike and motorcycle, and tv and tvmonitor.

The run stops if no detector name matches a dataset class, or if one name matches several.

When names don't match, pass a `class_map` from detector names to dataset names:

```python
report = odii.evaluate(
    det,
    "data.yaml",
    class_map={"automobile": "car", "bike": "bicycle"},
)
```

## Compare several models

`odii compare` measures the accuracy and speed of any number of models on one dataset:

```bash
odii compare voc2007 yolox-s=weights/yolox_s.pth yolov7=weights/v7.pt rfdetr-s --export
```

Give each model as `NAME=WEIGHTS`, or pass the path of a trained model, an ODII bundle, or a YOLO-style `.onnx` file. Add options for one model after commas, such as `best.pth,names=data.yaml,size=512`. RF-DETR and D-FINE names download their own weights. The dataset can be `voc2007` or your own images in any format on this page.

With `--export`, ODII also exports each PyTorch model to ONNX and measures the exported version. You need the `export` extra for that, and the `detr` extra for RF-DETR and D-FINE. For a quick look before a long run, add `--limit 100`.

ODII prints one table and saves it in the `comparison` folder, or the folder you give with `--out`:

- `results.md` has the table, the device, and the package versions.
- `results.json` has the same results, plus AP for each class.
- `bundles` has the exported models.

A full run can take hours. ODII saves each model as it finishes, so if you stop the run, use the same command to continue. To get reliable times, close other apps and keep a laptop plugged in.

## Compare two models

To find out whether one model is more accurate than another, evaluate both on the same dataset and compare the reports:

```python
old = odii.evaluate(old_det, "data.yaml")
old.save_predictions("runs/old.json")               # optional, to compare again later

new = odii.evaluate(new_det, "data.yaml")
comparison = new.compare(old)                       # new minus old
print(comparison.to_markdown())
comparison.assert_no_regression(max_ap_drop=0.01)   # 0.01 is 1 AP point
```

To load the saved file in another session, use `odii.evaluate_predictions("runs/old.json", "data.yaml")`.

On the command line, save the predictions of the first model and pass them to the second run:

```bash
odii eval yolox-s data.yaml --weights weights/yolox_s.pth --save-predictions runs/old.json
odii eval yolox-m data.yaml --weights weights/yolox_m.pth --baseline-predictions runs/old.json --max-ap-drop 1
```

With `--max-ap-drop 1`, the command exits with status 1 if AP drops by more than one point on the report's 0 to 100 scale.

The comparison gives each difference with a 95% interval. To get the interval, ODII resamples the images many times and measures how much the difference varies (a bootstrap). If the interval for AP includes 0, the report says there's no clear difference.

The bootstrap assumes that the images are independent, as in a folder of separate photos. Frames from one video look alike, which makes the interval too narrow, so treat it as a rough guide for video.

## Check TTA, tiling, and ensembles

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/compare.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/compare-light.svg">
    <img src="../assets/compare-light.svg" alt="Change in AP for YOLOX-s on Pascal VOC. A mirrored pass changed AP by +1.7, with a 95% interval from +1.5 to +1.9: a clear gain. 416-pixel tiles changed AP by -0.7, with an interval from -1.0 to -0.5: a clear loss." width="100%">
  </picture>
</p>

VOC photos are small and their objects are large, so test tiling on your own high-resolution photos.

To evaluate a wrapped detector, pass it to `odii.evaluate`. On the command line, use `--enhancer tta` or `--enhancer tiled`.

```python
tta = odii.tta(det, flips=("h",), scales=(1.0, 1.5))
report = odii.evaluate(tta, "data.yaml")
print(report.disagreement)
```

Compare the AP with that of the plain detector to see whether the wrapper helps.

TTA, tiling, and ensembles can also record how much their passes disagree about each box. The disagreement section of the report shows whether high disagreement points to wrong boxes. It has two AUROC values, both for the boxes kept at the operating confidence:

- For disagreement, the chance that a random wrong box has higher disagreement than a random right box.
- For confidence, the chance that a random wrong box has a lower score than a random right box.

An AUROC of 0.5 is a coin flip, and 1.0 is perfect. If disagreement doesn't beat confidence, use the score to pick boxes for review.

## Limits

- Evaluation covers boxes only, without masks or keypoints.
- `ms/image` times the detector call, including pre- and postprocessing, and leaves out reading the image. Compare speeds only on the same machine with the same settings.
- `--limit` picks random images with a fixed seed, so the same limit always gives the same images. Use the same limit for both runs of a comparison.

## Results

We ran these tests on all 4,952 images of the Pascal VOC 2007 test set with the default settings, in PyTorch on an Apple M5. The models guide has the [setup and the scores of every built-in model](models.md#accuracy). Your images can behave differently.

| Detector | AP | Small objects | Medium objects | Large objects | AP change from YOLOX-s (95% interval) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| YOLOX-s | 60.7 | 29.2 | 49.6 | 65.1 | |
| YOLOX-s, 416-pixel tiles | 60.0 | 30.9 | 51.6 | 63.6 | -0.7 (-1.0 to -0.5) |
| YOLOX-s, 416-pixel tiles, `drop_cut_boxes=False` | 55.7 | 29.3 | 47.3 | 59.0 | -5.1 (-5.4 to -4.7) |
| YOLOX-s, TTA with a mirrored pass | 62.4 | 30.9 | 51.3 | 67.0 | +1.7 (+1.5 to +1.9) |

Tiling found small and medium objects better and large ones worse. VOC images are at most 500 pixels wide or high and mostly show large objects, so overall AP fell. Tiling is meant for large images with small objects. Dropping cut boxes, which is the default, added 4.3 AP to tiling.

A mirrored pass also helped RF-DETR and D-FINE, but by less. Tiling lowered AP for RF-DETR nano and raised it slightly for D-FINE nano:

| Detector | AP | With tiles | Change (95% interval) | With TTA | Change (95% interval) |
| :--- | ---: | ---: | :--- | ---: | :--- |
| RF-DETR nano | 74.2 | 73.9 | -0.3 (-0.5 to -0.1) | 74.5 | +0.3 (+0.2 to +0.4) |
| D-FINE nano | 66.7 | 67.0 | +0.3 (+0.2 to +0.5) | 67.3 | +0.6 (+0.5 to +0.8) |

An ensemble doesn't always beat its best member. RF-DETR nano with D-FINE small scored 74.4, which isn't clearly different from RF-DETR nano alone (74.2). YOLOX-s with YOLOv9-s scored 68.3, below YOLOv9-s alone (69.1).

Disagreement was a weaker sign of a wrong box than the score:

| Detector | AUROC, disagreement | AUROC, confidence |
| :--- | ---: | ---: |
| YOLOX-s, TTA with a mirrored pass | 0.66 | 0.89 |
| YOLOX-s, 416-pixel tiles | 0.59 | 0.89 |

When some TTA or ensemble passes miss a box, its merged score already drops, so disagreement repeats much of the same information.
