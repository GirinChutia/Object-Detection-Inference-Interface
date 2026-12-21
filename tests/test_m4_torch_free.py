from __future__ import annotations

import subprocess
import sys


def test_all_m4_streaming_io_and_provenance_never_import_torch():
    code = """
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from odii.detections import Detections
from odii.io import FrameResult, export_coco_json, export_csv, export_yolo_dir, stream
from odii.pipeline import Pipeline
from odii.post import YoloNMS
from odii.pre import Letterbox
from odii.stages import ModelStage
from odii.weights import file_sha256


class _DummyModel(ModelStage):
    input_format = "rgb_float01_nchw"
    output_format = "yolo_xywh_obj_cls"
    is_torch = False

    def __call__(self, x):
        b = x.shape[0]
        raw = np.zeros((b, 2, 85), dtype=np.float32)
        for i in range(b):
            raw[i, 0, :5] = [160.0, 140.0, 80.0, 60.0, 0.9]
            raw[i, 0, 5] = 0.85
            raw[i, 1, :5] = [320.0, 220.0, 60.0, 50.0, 0.8]
            raw[i, 1, 7] = 0.75
        return raw


pipe = Pipeline(
    pre=Letterbox(640),
    model=_DummyModel(),
    post=YoloNMS(),
    class_names=["person", "bicycle", "car"],
    conf=0.25,
    iou=0.45,
    provenance=True,
)

with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for i in range(4):
        frame = np.full((240, 320, 3), fill_value=40 + i * 20, dtype=np.uint8)
        cv2.rectangle(frame, (20, 20), (120, 100), (0, 200, 100), -1)
        assert cv2.imwrite(str(img_dir / f"img_{i:02d}.jpg"), frame)

    # 1. odii.weights.file_sha256
    first_img = img_dir / "img_00.jpg"
    digest = file_sha256(first_img)
    assert isinstance(digest, str) and len(digest) == 64

    # 2. Pipeline(..., provenance=True).stream(dir, drop_frames=True)
    drop_results = list(pipe.stream(img_dir, drop_frames=True, prefetch=2))
    assert len(drop_results) >= 1
    for fr in drop_results:
        assert isinstance(fr, FrameResult)
        assert isinstance(fr.detections, Detections)
        assert "provenance" in fr.detections.meta
        assert fr.latency_ms >= 0.0

    # 3. Direct odii.io.stream with batch_size=2 and prefetch=2
    queued_results = list(stream(pipe, img_dir, batch_size=2, prefetch=2))
    assert len(queued_results) == 4
    first_det = queued_results[0].detections
    first_img_arr = queued_results[0].image
    assert "provenance" in first_det.meta

    # 4. Detections.{crops, to_yolo, to_coco, to_csv}
    crops = first_det.crops(first_img_arr, pad=0.1, square=True)
    assert isinstance(crops, list) and len(crops) == len(first_det)
    yolo_lines = first_det.to_yolo(first_img_arr.shape[:2], include_conf=True)
    assert isinstance(yolo_lines, list) and len(yolo_lines) == len(first_det)
    coco_anns = first_det.to_coco(image_id=1, start_ann_id=1)
    assert isinstance(coco_anns, list) and len(coco_anns) == len(first_det)
    csv_text = first_det.to_csv(include_header=True)
    assert isinstance(csv_text, str) and csv_text.splitlines()[0].startswith("x1,y1,x2,y2")

    # 5. odii.io.{export_yolo_dir, export_coco_json, export_csv}
    export_items = [
        (Path(fr.source).name, fr.image.shape[:2], fr.detections)
        for fr in queued_results
    ]
    yolo_dir = export_yolo_dir(export_items, tmp_path / "yolo_labels", include_conf=True)
    assert len(list(yolo_dir.glob("*.txt"))) == 4

    coco_path = export_coco_json(export_items, tmp_path / "coco.json")
    coco_payload = json.loads(coco_path.read_text(encoding="utf-8"))
    assert len(coco_payload["images"]) == 4
    assert "annotations" in coco_payload and "categories" in coco_payload

    csv_path = export_csv(export_items, tmp_path / "dets.csv")
    csv_lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert csv_lines[0] == "source,x1,y1,x2,y2,score,class_id,class_name"

assert "torch" not in sys.modules, f"Unexpected torch import: {sys.modules.get('torch')}"
sys.exit(int("torch" in sys.modules))
"""
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, (
        f"torch was imported or M4 audit failed (rc={proc.returncode}):\n"
        f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
    )
