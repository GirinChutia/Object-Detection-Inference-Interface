"""`odii` command line: `odii models`, `odii predict MODEL IMAGE --weights W`."""

from __future__ import annotations

import argparse
import json
import sys


def _models_table() -> str:
    from tabulate import tabulate

    from . import api

    rows = []
    for m in api.list_models():
        dev = m.get("devices", {})
        rows.append([m["name"], m.get("family", ""), m.get("input_size", ""),
                     m.get("weights_ext", ""), ", ".join(f"{k}:{v}" for k, v in dev.items()),
                     m.get("license", ""), m.get("weights_url", "")])
    return tabulate(rows, headers=["name", "family", "input", "weights", "devices", "license",
                                   "get weights"])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="odii", description="Object Detection Inference Interface")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("models", help="list available models")
    q = sub.add_parser("predict", help="run a model on an image")
    q.add_argument("model")
    q.add_argument("image")
    q.add_argument("--weights", required=True)
    q.add_argument("--config", help="darknet .cfg (yolov3/yolov4 custom models)")
    q.add_argument("--exp", help="YOLOX experiment file (custom models)")
    q.add_argument("--names", help="class names file (one per line)")
    q.add_argument("--conf", type=float, default=0.5)
    q.add_argument("--iou", type=float, default=0.45)
    q.add_argument("--device", default="auto")
    q.add_argument("--save", help="write an annotated image here")
    q.add_argument("--json", action="store_true", help="print detections as JSON")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "models":
        print(_models_table())
        return 0
    import odii
    from odii.pipeline import read_image

    kw = {}
    if args.config:
        kw["config"] = args.config
    if args.exp:
        kw["exp"] = args.exp
    try:
        det = odii.load(args.model, weights=args.weights, device=args.device,
                        class_names=args.names, **kw)
        img = read_image(args.image)
        res = det(img, conf=args.conf, iou=args.iou)
    except (KeyError, FileNotFoundError, ValueError) as e:
        print(f"error: {e.args[0] if isinstance(e, KeyError) else e}", file=sys.stderr)
        return 2
    if args.save:
        res.save(img, args.save)
    if args.json:
        print(json.dumps(res.to_dict()))
    else:
        for box, score, name in zip(res.xyxy, res.scores, res.labels()):
            print(f"{name:<16} {score:.3f}  " + " ".join(f"{v:.0f}" for v in box))
        print(f"{len(res)} detections", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
