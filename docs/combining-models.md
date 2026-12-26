# Combine models, passes, and tiles

ODII can run more than one pass on an image and merge the boxes:

| Wrapper | What it runs | Try it when |
| :--- | :--- | :--- |
| `odii.ensemble` | Several models | You have two or more models of similar accuracy |
| `odii.tta` | One model on flipped or resized copies | You can afford extra time per image |
| `odii.tiled` | One model on overlapping crops | Objects are small in a large photo |

Each one takes longer than a single pass, and none is certain to help. This guide explains the settings that matter most and how to check them on your own photos.

## Start here

```python
import odii

a = odii.load("rfdetr-s", weights="Roboflow/rf-detr-small")
b = odii.load("dfine-s", weights="ustc-community/dfine-small-coco")

both = odii.ensemble([a, b], weights=[3, 1], merge_iou=0.55)
dets = both("photo.jpg", conf=0.3)
```

1. Measure each model alone. The best one is the score to beat.
2. Give the more accurate model a higher weight.
3. Start with `merge_iou=0.55`. Try values up to 0.75 if you need tight boxes.
4. Choose the confidence again, because merging changes the scores.
5. Keep the ensemble only if it beats your best model by enough to justify the extra time.

In ODII Studio, load two or more models and open **Combine models** on the Inspect tab. It has the same settings: a weight for each model, **Match overlap** (`merge_iou`), and **Merge**.

## Two overlap settings

IoU measures how much two boxes overlap, from 0 (not at all) to 1 (identical). ODII uses it for two different jobs:

| Setting | Question it answers | Applies to |
| :--- | :--- | :--- |
| `iou` | Did one model draw the same object twice? | Models that use NMS, such as YOLO |
| `merge_iou` | Did two passes find the same object? | Ensembles, TTA, and tiling, with every merge method except `soft_nms` |

RF-DETR and D-FINE are trained to give one box per object, so they don't need NMS [[1]](#references). Their boxes still need matching when you combine them with another model, so `merge_iou` matters even when `iou` does nothing.

Published methods also keep the two apart. In the Weighted Boxes Fusion paper, each model runs its own NMS, and the fusion step then has its own threshold [[2]](#references). SAHI, the paper that introduced sliced inference, defines a separate matching threshold for merging slices [[3]](#references).

If you don't set `merge_iou`, ODII uses the value of `iou` for both jobs. In Studio, **IoU threshold** is `iou`, and each **Match overlap** slider is a `merge_iou`. For combined models, Studio starts it at 0.55.

### Which value to use

| Value | Effect |
| :--- | :--- |
| Too low | Neighboring objects are merged into one box, and loosely matching boxes blur the edges |
| Too high | The same object keeps two boxes |

| Source | Matching IoU |
| :--- | :--- |
| Weighted Boxes Fusion paper, general advice [[2]](#references) | 0.55 |
| The same paper, tuned for two models on COCO [[2]](#references) | 0.59 for AP50, 0.75 for AP, 0.77 for AP75 |
| Global Wheat Detection on Kaggle, 1st place [[4]](#references) | Searched from about 0.48 to 0.60 |
| SIIM COVID-19 Detection on Kaggle, 1st place [[5]](#references) | 0.60, with 0.50 for YOLO's own NMS |
| MaCVi 2026 thermal detection, top three teams [[6]](#references) | 0.74, 0.72, and 0.76 |

The pattern is that 0.55 to 0.60 suits work where finding the object is enough, and 0.70 to 0.77 suits work that needs exact edges. Our own results below agree.

## Weights

An ensemble treats its models as equals unless you give it weights. A weaker model then pulls the result down.

A large study of detector ensembles found that simple combinations often do worse than their best member, because one model's 0.8 can mean something different from another's. The most confident model takes over, even if it isn't the most accurate [[7]](#references). The authors fix this by calibrating the scores first. ODII doesn't calibrate scores, but weights are a simple partial fix. The Weighted Boxes Fusion authors also tuned theirs on validation data [[2]](#references).

- Give the best model the highest weight, for example `weights=[3, 1]`.
- Weights only affect `merge="wbf"`.
- If a model needs a very small weight to stop it doing harm, leave it out.

## Merge method

| `merge=` | What it does | Use it when |
| :--- | :--- | :--- |
| `"wbf"` (default) | Averages matching boxes. Lowers the score of a box that only some passes found [[2]](#references) | Agreement between passes should count |
| `"nms"` | Keeps the best box and drops those that match it | You want to keep objects that only one model finds |
| `"soft_nms"` | Lowers the score of overlapping boxes instead of dropping them [[8]](#references). The more they overlap, the lower the score, so it has no overlap limit to set | Objects overlap in crowds |
| `"diou_nms"` | Like `nms`, but keeps boxes whose centers are far apart [[9]](#references) | Objects sit side by side |

With `wbf`, an ensemble can return **fewer** boxes than one of its models at the same confidence. That's expected: two models that agree keep their score, and a box found by one of two equal models loses half of its score. Lower `conf` if you lose objects you need.

## Test-time augmentation

Start with a left-right flip, which is the default. Use a vertical flip only if upside-down objects are normal in your photos.

Don't expect a large gain from RF-DETR and D-FINE. The authors of DINO, a related model, report that TTA helped it less than it helps older detectors, and that the usual way of merging passes made results worse, because it removed correct boxes [[10]](#references). A higher `merge_iou` removes fewer of them.

Check that it helps before you use it. For image classification, researchers found that TTA can turn many correct answers into wrong ones even when average accuracy goes up [[11]](#references).

## Tiling

Tiling is for small objects in large photos. In the SAHI paper, it raised AP by 5.1 to 6.8 points on two sets of aerial and satellite images [[3]](#references). It can hurt when objects are large, because tiles cut them into pieces. In [our test on Pascal VOC](evaluation.md#check-tta-tiling-and-ensembles), where most objects are large, 416-pixel tiles lowered AP by 0.7 points.

We haven't measured the best `merge_iou` for tiling. The SAHI library uses 0.5, but it measures overlap differently, so its value doesn't carry over.

## What we measured

These results are for 1,500 random photos from the Pascal VOC 2007 test set. Higher is better. AP rewards tight boxes, and AP50 accepts loose ones.

| Setup | `merge_iou` | AP | AP50 |
| :--- | :--- | :--- | :--- |
| `rfdetr-s` alone | | 75.1 | 93.7 |
| `dfine-s` alone | | 69.5 | 89.2 |
| Both, equal weights | 0.45 | 73.0 | 93.0 |
| Both, equal weights | 0.55 | 73.7 | 93.5 |
| Both, equal weights | 0.75 | 74.6 | 93.0 |
| Both, weights 3 and 1 | 0.55 | 74.6 | 94.1 |
| Both, weights 3 and 1 | 0.75 | **75.6** | **94.1** |
| `rfdetr-s` with a flip | 0.45 | 74.1 | 93.1 |
| `rfdetr-s` with a flip | 0.55 | 74.6 | 93.7 |
| `rfdetr-s` with a flip | 0.75 | 75.5 | 93.9 |

- With equal weights, the ensemble was worse than RF-DETR alone at every value we tried.
- With better settings, both the ensemble and the flip gained about half a point, for about twice the work.
- We chose the settings on the same photos we report, so expect a slightly smaller gain on new photos.
- We merged saved boxes with scores of 0.01 or more, so these numbers aren't comparable with the full results in the [evaluation guide](evaluation.md#results).

## Test on your own photos

Use labeled photos like the ones you'll run on. Set `merge_iou` yourself when you evaluate: `odii.evaluate` uses `iou=0.65` by default, and without `merge_iou` that value also controls the merging.

```python
best = odii.evaluate(a, "data.yaml")
print("best model alone", round(100 * best.map, 1))

for weights in ([1, 1], [2, 1], [3, 1]):
    for merge_iou in (0.55, 0.65, 0.75):
        both = odii.ensemble([a, b], weights=weights, merge_iou=merge_iou)
        report = odii.evaluate(both, "data.yaml")
        print(weights, merge_iou, round(100 * report.map, 1))
```

Choose the settings on one set of photos and check the final choice on another. If you tune and report on the same photos, the result looks better than it is. The [evaluation guide](evaluation.md) covers dataset formats and how to tell a real difference from noise.

## References

Peer-reviewed papers:

- **[1]** N. Carion et al. "End-to-End Object Detection with Transformers." ECCV 2020. [doi:10.1007/978-3-030-58452-8_13](https://doi.org/10.1007/978-3-030-58452-8_13)
- **[2]** R. Solovyev, W. Wang, T. Gabruseva. "Weighted boxes fusion: Ensembling boxes from different object detection models." *Image and Vision Computing*, 2021. [doi:10.1016/j.imavis.2021.104117](https://doi.org/10.1016/j.imavis.2021.104117) ([preprint](https://arxiv.org/abs/1910.13302))
- **[3]** F. C. Akyon, S. O. Altinuc, A. Temizel. "Slicing Aided Hyper Inference and Fine-Tuning for Small Object Detection." IEEE ICIP 2022. [doi:10.1109/ICIP46576.2022.9897990](https://doi.org/10.1109/ICIP46576.2022.9897990) ([preprint](https://arxiv.org/abs/2202.06934))
- **[7]** K. Oksuz, S. Kuzucu, T. Joy, P. K. Dokania. "MoCaE: Mixture of Calibrated Experts Significantly Improves Object Detection." *Transactions on Machine Learning Research*, 2024. ([preprint](https://arxiv.org/abs/2309.14976))
- **[8]** N. Bodla, B. Singh, R. Chellappa, L. S. Davis. "Soft-NMS: Improving Object Detection with One Line of Code." ICCV 2017. [doi:10.1109/ICCV.2017.593](https://doi.org/10.1109/ICCV.2017.593)
- **[9]** Z. Zheng et al. "Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression." AAAI 2020. [doi:10.1609/aaai.v34i07.6999](https://doi.org/10.1609/aaai.v34i07.6999)
- **[11]** D. Shanmugam, D. Blalock, G. Balakrishnan, J. Guttag. "Better Aggregation in Test-Time Augmentation." ICCV 2021. [doi:10.1109/ICCV48922.2021.00125](https://doi.org/10.1109/ICCV48922.2021.00125)

Competition code, reports, and preprints:

- **[4]** [Global Wheat Detection, 1st place code](https://github.com/dungnb1333/global-wheat-dection-2020). Kaggle, 2020.
- **[5]** [SIIM-FISABIO-RSNA COVID-19 Detection, 1st place code](https://github.com/dungnb1333/SIIM-COVID19-Detection). Kaggle, 2021.
- **[6]** ["4th Workshop on Maritime Computer Vision (MaCVi): Challenge Overview."](https://arxiv.org/abs/2604.13244) arXiv, 2026.
- **[10]** H. Zhang et al. ["DINO: DETR with Improved DeNoising Anchor Boxes for End-to-End Object Detection."](https://arxiv.org/abs/2203.03605) arXiv, 2022. See Appendix A.
