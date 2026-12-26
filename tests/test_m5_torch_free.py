"""Torch-free audit for M5 runtime, bundle, export import, and serve helpers."""

from __future__ import annotations

import subprocess
import sys


def test_all_m5_runtime_bundle_export_and_serve_never_import_torch():
    code = """
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import odii
from odii.pipeline import Pipeline
from odii.post import YoloNMS
from odii.pre import Letterbox
from odii.runtime import (
    InferenceServer,
    OnnxStage,
    export as runtime_export,
    load_bundle,
    serialize_pipeline_manifest,
    write_manifest,
)
from odii.runtime.serve import _parse_multipart_image


class _FakeSession:
    def __init__(self):
        self._inputs = [SimpleNamespace(name="images", shape=[1, 3, 640, 640])]
        self._outputs = [SimpleNamespace(name="output")]

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs

    def run(self, output_names, feed_dict):
        x = next(iter(feed_dict.values()))
        b = x.shape[0]
        out = np.zeros((b, 2, 85), dtype=np.float32)
        for i in range(b):
            out[i, 0, :5] = [160.0, 140.0, 80.0, 60.0, 0.9]
            out[i, 0, 5] = 0.85
            out[i, 1, :5] = [320.0, 220.0, 60.0, 50.0, 0.8]
            out[i, 1, 7] = 0.75
        return [out]


assert callable(runtime_export)

# 1. OnnxStage with fake session
session = _FakeSession()
stage = OnnxStage(
    None,
    input_format="rgb_float01_nchw",
    output_format="yolo_xywh_obj_cls",
    num_classes=80,
    session=session,
)
assert stage.is_torch is False
sample = np.zeros((1, 3, 640, 640), dtype=np.float32)
raw = stage(sample)
assert raw.shape == (1, 2, 85)

# 2. serialize_pipeline_manifest & write_manifest
pipe = Pipeline(
    pre=Letterbox(640),
    model=stage,
    post=YoloNMS(),
    class_names=["person", "bicycle", "car"],
    conf=0.25,
    iou=0.45,
    model_name="fake_yolo",
)
manifest = serialize_pipeline_manifest(
    pipe,
    model_name="fake_yolo",
    onnx_filename="model.onnx",
)
assert manifest["schema_version"] == 1
assert manifest["model_name"] == "fake_yolo"

with tempfile.TemporaryDirectory() as tmp:
    bundle_dir = Path(tmp) / "bundle"
    manifest_path = write_manifest(manifest, bundle_dir)
    assert manifest_path.is_file()

    # 3. load_bundle with injected fake session
    loaded_from_bundle = load_bundle(bundle_dir, _session=session)
    assert isinstance(loaded_from_bundle, Pipeline)
    assert loaded_from_bundle.model.is_torch is False
    img = np.full((240, 320, 3), 114, dtype=np.uint8)
    dets = loaded_from_bundle(img)
    assert len(dets) >= 1

    # 4. odii.load(bundle_dir, _session=...)
    loaded_via_odii = odii.load(bundle_dir, _session=session)
    assert isinstance(loaded_via_odii, Pipeline)
    dets2 = loaded_via_odii(img)
    assert len(dets2) == len(dets)

    # 5. InferenceServer instantiation and helper audit (no socket bind needed)
    server = InferenceServer(
        loaded_via_odii,
        host="127.0.0.1",
        port=0,
        max_concurrency=2,
        warmup=False,
        info={"bundle": "fake_yolo"},
    )
    info = server._build_info()
    assert info["runtime"] == "onnx"
    assert info["bundle"] == "fake_yolo"
    assert info["class_names"] == ["person", "bicycle", "car"]

    boundary = "----odii-test-boundary"
    body = (
        f"--{boundary}\\r\\n"
        'Content-Disposition: form-data; name="image"; filename="sample.jpg"\\r\\n'
        "Content-Type: image/jpeg\\r\\n\\r\\n"
    ).encode("latin-1") + b"FAKEJPEG" + f"\\r\\n--{boundary}--\\r\\n".encode("latin-1")
    extracted = _parse_multipart_image(
        f"multipart/form-data; boundary={boundary}",
        body,
    )
    assert extracted == b"FAKEJPEG"

# 6. a Faster R-CNN bundle: manifest, load, run and test-time augmentation
from odii.models.fasterrcnn import FasterRCNNPostprocessor, ShortestEdgeResize


class _FakeRCNN(_FakeSession):
    def __init__(self):
        self._inputs = [SimpleNamespace(name="images", shape=["batch", 3, "height", "width"])]
        self._outputs = [SimpleNamespace(name="scores"), SimpleNamespace(name="boxes")]

    def run(self, output_names, feed_dict):
        b = next(iter(feed_dict.values())).shape[0]
        scores = np.tile(np.array([[[0.1, 0.9]]], np.float32), (b, 1, 1))
        boxes = np.tile(np.array([10, 10, 40, 40], np.float32), (b, 1, 2, 1))
        return [scores, boxes]


session = _FakeRCNN()
pre, post = ShortestEdgeResize(64, 128), FasterRCNNPostprocessor(1)
stage = OnnxStage(None, session=session, input_format=pre.output_format,
                  output_format=post.input_format, num_classes=1)
with tempfile.TemporaryDirectory() as tmp:
    write_manifest(serialize_pipeline_manifest(Pipeline(pre, stage, post, class_names=["a"])), tmp)
    det = odii.load(tmp, _session=session, size=64)
    img = np.full((48, 80, 3), 114, dtype=np.uint8)
    assert len(det(img)) == 1
    assert len(odii.tta(det, scales=(1.0, 1.5))(img, conf=0.1)) >= 1

assert "torch" not in sys.modules, f"Unexpected torch import: {sys.modules.get('torch')}"
sys.exit(int("torch" in sys.modules))
"""
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, (
        f"torch was imported or M5 audit failed (rc={proc.returncode}):\n"
        f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
    )
