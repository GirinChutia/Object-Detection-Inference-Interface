"""Record what each model detects on tests/images, so a later change shows up in test_parity.py.

  ODII_WEIGHTS_DIR=... python scripts/capture_baselines.py [--models yolov7] [--out tests/baselines]

Only re-record a baseline when the change in detections is intended.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

import odii

ROOT = Path(__file__).resolve().parents[1]

# name -> (weights file, cfg file or None)
MODELS = {
    "yolox-s": ("yolox_s.pth", None),
    "yolov3": ("yolov3.weights", "yolov3.cfg"),
    "yolov4": ("yolov4.weights", "yolov4.cfg"),
    "yolov7": ("v7.pt", None),
    "yolov9-t": ("v9-t.pt", None),
}
RUNS = {"default": (0.5, 0.45), "low": (0.25, 0.45)}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "tests/baselines"))
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    a = ap.parse_args()
    wd = Path(os.environ["ODII_WEIGHTS_DIR"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in a.models:
        wfile, cfile = MODELS[name]
        kw = {"config": wd / cfile} if cfile else {}
        detector = odii.load(name, weights=wd / wfile, device="cpu", **kw)
        rec = {
            "model": name,
            "device": "cpu",
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "weights_file": wfile,
            "weights_sha256": sha256(wd / wfile),
            "cfg_file": cfile,
            "cfg_sha256": sha256(wd / cfile) if cfile else None,
            "results": {},
        }
        for img in sorted((ROOT / "tests/images").glob("*.jpg")):
            for run, (conf, iou) in RUNS.items():
                det = detector(str(img), conf=conf, iou=iou)
                rec["results"][f"{img.name}|{run}"] = {
                    "conf": conf, "iou": iou, "boxes": det.xyxy.tolist(),
                    "scores": det.scores.tolist(), "classes": det.class_ids.tolist(),
                }
                print(name, img.name, run, len(det), flush=True)
        (out / f"{name}.json").write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
