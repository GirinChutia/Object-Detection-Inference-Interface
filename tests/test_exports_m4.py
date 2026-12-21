from __future__ import annotations

import inspect
import json
import subprocess
import sys

import numpy as np
import pytest

from odii.detections import Detections
from odii.io.exports import export_coco_json, export_csv, export_yolo_dir


def test_detections_crops_and_exports():
    img = np.arange(100 * 200 * 3, dtype=np.uint8).reshape(100, 200, 3)
    d = Detections([[10, 20, 50, 60], [180, 80, 210, 110]], [0.9, 0.7], [0, 1], ["car", "dog"])

    crops = d.crops(img, pad=5)
    assert len(crops) == 2 and crops[0].shape == (50, 50, 3)
    assert crops[1].shape[0] > 0 and crops[1].shape[1] > 0  # clamped to image bounds

    sq = d.crops(img, square=True)
    assert sq[0].shape[0] == sq[0].shape[1]

    yolo = d.to_yolo((100, 200), include_conf=True)
    assert len(yolo) == 2 and yolo[0].startswith("0 0.150000 0.400000 0.200000 0.400000 0.900000")

    coco = d.to_coco(image_id=7, start_ann_id=10)
    assert len(coco) == 2 and coco[0]["id"] == 10 and coco[0]["image_id"] == 7
    assert coco[0]["bbox"] == [10.0, 20.0, 40.0, 40.0] and coco[0]["area"] == 1600.0

    csv_text = d.to_csv()
    lines = csv_text.strip().splitlines()
    assert len(lines) == 3 and lines[0].startswith("x1,y1,x2,y2,score,class_id,class_name")

    # Empty detections
    e = Detections.empty(["car"])
    assert e.crops(img) == [] and e.to_yolo((100, 200)) == [] and e.to_coco() == []
    assert len(e.to_csv().strip().splitlines()) == 1


def test_crops_fractional_pad_copy_and_edge_cases():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    d = Detections([[50, 30, 90, 50]], [0.8], [0], ["car"])

    # Fractional pad: w=40 -> pad_x=4 (x: 46..94, 48px), h=20 -> pad_y=2 (y: 28..52, 24px)
    frac = d.crops(img, pad=0.1)
    assert len(frac) == 1 and frac[0].shape == (24, 48, 3)

    # Returned crops are copies, not views
    frac[0][0, 0, 0] = 255
    assert img[28, 46, 0] == 0

    # Degenerate box entirely outside image is skipped cleanly
    out_of_bounds = Detections([[250, 150, 300, 200], [10, 10, 20, 20]], [0.9, 0.8], [0, 0], ["car"])
    kept = out_of_bounds.crops(img)
    assert len(kept) == 1 and kept[0].shape == (10, 10, 3)

    # In-bounds zero-area boxes (even with fractional coords or pad > 0) are skipped
    zero_area = Detections(
        [[10.2, 20.5, 10.2, 20.5], [10, 20, 10, 60], [10, 10, 20, 20]],
        [0.9, 0.8, 0.7],
        [0, 0, 0],
        ["car"],
    )
    assert len(zero_area.crops(img)) == 1
    assert len(zero_area.crops(img, pad=5)) == 1

    # Negative pad or bool pad rejected
    with pytest.raises(ValueError):
        d.crops(img, pad=-1)
    with pytest.raises(ValueError):
        d.crops(img, pad=True)  # type: ignore[arg-type]


def test_to_yolo_coco_csv_edge_cases():
    d = Detections([[10, 20, 50, 60]], [0.9], [0], ["car"])

    yolo_no_conf = d.to_yolo((100, 200), include_conf=False)
    assert yolo_no_conf == ["0 0.150000 0.400000 0.200000 0.400000"]

    with pytest.raises(ValueError):
        d.to_yolo((0, 200))
    with pytest.raises(ValueError):
        d.to_yolo((100, -1))

    csv_no_header = d.to_csv(include_header=False)
    assert len(csv_no_header.strip().splitlines()) == 1
    assert "car" in csv_no_header


def test_batch_dataset_exporters(tmp_path):
    d = Detections([[10, 20, 50, 60]], [0.9], [0], ["car", "dog"])
    items = [("img_01.jpg", (100, 200), d)]
    export_yolo_dir(items, tmp_path / "yolo")
    assert (tmp_path / "yolo" / "img_01.txt").is_file()

    coco_path = tmp_path / "coco.json"
    export_coco_json(items, coco_path)
    data = json.loads(coco_path.read_text(encoding="utf-8"))
    assert len(data["images"]) == 1 and len(data["annotations"]) == 1 and len(data["categories"]) == 2

    csv_path = tmp_path / "dets.csv"
    export_csv(items, csv_path)
    assert "img_01.jpg" in csv_path.read_text(encoding="utf-8")


def test_exports_do_not_import_torch():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, odii.detections, odii.io.exports; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    import odii.detections
    import odii.io.exports

    assert "import torch" not in inspect.getsource(odii.detections)
    assert "import torch" not in inspect.getsource(odii.io.exports)
