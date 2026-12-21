"""Batch dataset exporters for Detections (YOLO, COCO JSON, CSV)."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from odii.detections import Detections

ExportItem = tuple[str, tuple[int, int], Detections]


def export_yolo_dir(
    results: Sequence[ExportItem],
    out_dir: str | Path,
    include_conf: bool = False,
) -> Path:
    """Write one YOLO ``.txt`` label file per item into ``out_dir``."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    for source_name, image_shape, dets in results:
        stem = Path(source_name).stem
        lines = dets.to_yolo(image_shape, include_conf=include_conf)
        content = ("\n".join(lines) + "\n") if lines else ""
        (target / f"{stem}.txt").write_text(content, encoding="utf-8")
    return target


def export_coco_json(
    results: Sequence[ExportItem],
    out_path: str | Path,
    class_names: Sequence[str] | None = None,
) -> Path:
    """Write a COCO-format JSON dataset file from batch detection results."""
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    cat_map: dict[int, str] = {}

    if class_names is not None:
        for cid, name in enumerate(class_names):
            cat_map[cid] = str(name)

    next_ann_id = 1
    for image_id, (source_name, image_shape, dets) in enumerate(results, start=1):
        h, w = image_shape[:2]
        if h <= 0 or w <= 0:
            raise ValueError(f"image_shape height and width must be > 0, got {(h, w)!r}")
        images.append(
            {
                "id": image_id,
                "file_name": str(source_name),
                "height": int(h),
                "width": int(w),
            }
        )
        anns = dets.to_coco(image_id=image_id, start_ann_id=next_ann_id)
        annotations.extend(anns)
        next_ann_id += len(anns)

        if class_names is None:
            for cid, name in enumerate(dets.class_names):
                cat_map.setdefault(cid, name)
            for cid in dets.class_ids:
                c = int(cid)
                cat_map.setdefault(c, dets._name(c))

    categories = [{"id": cid, "name": cat_map[cid]} for cid in sorted(cat_map)]
    payload = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def export_csv(
    results: Sequence[ExportItem],
    out_path: str | Path,
) -> Path:
    """Write batch detections to a single CSV file."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["source", "x1", "y1", "x2", "y2", "score", "class_id", "class_name"])
        for source_name, _image_shape, dets in results:
            for box, score, cid in zip(dets.xyxy, dets.scores, dets.class_ids):
                x1, y1, x2, y2 = (float(v) for v in box)
                c = int(cid)
                writer.writerow([str(source_name), x1, y1, x2, y2, float(score), c, dets._name(c)])
    return target
