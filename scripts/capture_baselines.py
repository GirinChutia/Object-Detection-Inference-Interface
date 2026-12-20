"""Capture parity baselines from the legacy `odii.INFERENCE` (v0.1.0 code, CPU).

Run inside a legacy env (python 3.10, torch 2.1-2.5, numpy<2):
  git worktree add /tmp/legacy v0.1.0-legacy   # or main before the restructure
  ODII_LEGACY_SRC=/tmp/legacy/src ODII_WEIGHTS_DIR=... python scripts/capture_baselines.py [--out tests/baselines]
Weights/cfg are looked up by the file names in MODELS below.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

ROOT = Path(__file__).resolve().parents[1]
# The legacy code must come from a pristine checkout of the legacy tag (git worktree),
# since it appends src/odii to sys.path and new top-level packages would shadow upstream ones.
LEGACY_SRC = Path(os.environ.get("ODII_LEGACY_SRC", ROOT / "src"))
sys.path.insert(0, str(LEGACY_SRC))
from odii.yolo_model import INFERENCE

# name -> (legacy model_name, weights file, cfg file or None)
MODELS = {
    "yolox-s": ("yolox_s", "yolox_s.pth", None),
    "yolov3": ("yolov3", "yolov3.weights", "yolov3.cfg"),
    "yolov4": ("yolov4", "yolov4.weights", "yolov4.cfg"),
    "yolov6s": ("yolov6", "yolov6s.pt", None),
    "yolov7": ("yolov7", "yolov7.pt", None),
}
RUNS = {"default": (0.5, 0.45), "low": (0.25, 0.45)}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_list(x):
    return np.asarray(x, dtype=float).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "tests/baselines"))
    ap.add_argument("--images", nargs="*", default=sorted(str(p) for p in (ROOT / "tests/images").glob("*.jpg")))
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    a = ap.parse_args()
    wd = Path(os.environ["ODII_WEIGHTS_DIR"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for key in a.models:
        legacy_name, wfile, cfile = MODELS[key]
        paths = {"weights": str(wd / wfile), "config": str(wd / cfile) if cfile else None}
        inf = INFERENCE(model_name=legacy_name, model_paths=paths, device="cpu")
        rec = {
            "model": key,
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
        for img in a.images:
            for run, (conf, iou) in RUNS.items():
                r = inf.infer_image(img, confidence_threshold=conf, nms_threshold=iou)
                rec["results"][f"{Path(img).name}|{run}"] = {
                    "conf": conf, "iou": iou,
                    "boxes": to_list(r["boxes"]), "scores": to_list(r["scores"]),
                    "classes": [int(c) for c in r["classes"]],
                }
                print(key, Path(img).name, run, len(r["scores"]), flush=True)
        (out / f"{key}.json").write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
