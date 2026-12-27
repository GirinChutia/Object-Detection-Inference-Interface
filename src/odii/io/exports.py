"""Batch dataset exporters for Detections (YOLO, COCO JSON, CSV)."""

from __future__ import annotations

import csv
import json
import warnings
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from odii.detections import Detections

ExportItem = tuple[str, tuple[int, int], Detections]


def _label_stems(sources: Sequence[str]) -> list[str]:
    """One label file name per source: the file stem, qualified only where stems collide."""
    stems = [Path(s).stem for s in sources]
    # casefold: names differing only in case are one file on macOS and Windows
    counts = Counter(s.casefold() for s in stems)
    taken = {s.casefold() for s in stems if counts[s.casefold()] == 1}
    qualified = [f"{Path(src).parent.name}_{s}".lstrip("_") for src, s in zip(sources, stems)]
    q_counts = Counter(q.casefold() for q in qualified)
    out: list[str] = []
    for stem, name in zip(stems, qualified):
        if counts[stem.casefold()] == 1:
            out.append(stem)
            continue
        candidate, n = name, 0
        while candidate.casefold() in taken or (q_counts[name.casefold()] > 1 and candidate == name):
            candidate = f"{name}_{n:06d}"
            n += 1
        taken.add(candidate.casefold())
        out.append(candidate)
    renamed = sum(a != b for a, b in zip(out, stems))
    if renamed:
        warnings.warn(
            f"export_yolo_dir: {renamed} sources share a file stem; their label files are "
            "named <parent>_<stem>[_NNNNNN] in input order.",
            UserWarning,
            stacklevel=3,
        )
    return out


def _check_shape(source: str, image_shape: Sequence[int], dets: Detections) -> None:
    """Warn when boxes only fit the image with its sides swapped: a (width, height) shape."""
    h, w = image_shape[:2]
    if len(dets) == 0 or h <= 0 or w <= 0:
        return
    right, bottom = dets.xyxy[:, 2].max(), dets.xyxy[:, 3].max()
    # a box a few pixels past the edge is normal for some models, so it alone says nothing
    if (right > w + 1 or bottom > h + 1) and right <= h + 1 and bottom <= w + 1:
        warnings.warn(
            f"{source}: boxes reach ({right:.0f}, {bottom:.0f}), outside image_shape "
            f"{(h, w)}. image_shape is (height, width), as in image.shape[:2].",
            UserWarning,
            stacklevel=3,
        )


def export_yolo_dir(
    results: Sequence[ExportItem],
    out_dir: str | Path,
    include_conf: bool = False,
) -> Path:
    """Write one YOLO ``.txt`` label file per item into ``out_dir``.

    Each item of ``results`` is ``(source_name, image_shape, detections)``. ``image_shape`` is
    ``(height, width)``, as in ``image.shape[:2]``.

    Files are named after the source's stem. Sources sharing a stem (``cam1/0001.jpg`` and
    ``cam2/0001.jpg``, frames of one video) get ``<parent>_<stem>[_NNNNNN]`` in input order.
    """
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    items = list(results)
    for stem, (source, image_shape, dets) in zip(_label_stems([it[0] for it in items]), items):
        _check_shape(source, image_shape, dets)
        lines = dets.to_yolo(image_shape, include_conf=include_conf)
        content = ("\n".join(lines) + "\n") if lines else ""
        (target / f"{stem}.txt").write_text(content, encoding="utf-8")
    return target


def export_coco_json(
    results: Sequence[ExportItem],
    out_path: str | Path,
    class_names: Sequence[str] | None = None,
) -> Path:
    """Write a COCO-format JSON dataset file from batch detection results.

    Each item of ``results`` is ``(source_name, image_shape, detections)``. ``image_shape`` is
    ``(height, width)``, as in ``image.shape[:2]``.
    """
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
        _check_shape(source_name, image_shape, dets)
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
    """Write batch detections to a single CSV file.

    A ``track_id`` column is added when any item has track IDs; it is blank for the others.
    """
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    items = list(results)
    tracked = any(dets.track_ids is not None for _, _, dets in items)
    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        header = ["source", "x1", "y1", "x2", "y2", "score", "class_id", "class_name"]
        writer.writerow(header + ["track_id"] if tracked else header)
        for source_name, _image_shape, dets in items:
            for i, (box, score, cid) in enumerate(zip(dets.xyxy, dets.scores, dets.class_ids)):
                x1, y1, x2, y2 = (float(v) for v in box)
                c = int(cid)
                row = [str(source_name), x1, y1, x2, y2, float(score), c, dets._name(c)]
                if tracked:
                    row.append("" if dets.track_ids is None else int(dets.track_ids[i]))
                writer.writerow(row)
    return target
