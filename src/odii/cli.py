"""`odii` command line: `odii models`, `odii predict`, `odii export`, `odii serve`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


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

    e = sub.add_parser("export", help="export a model to a self-contained ODII ONNX bundle")
    e.add_argument("model")
    e.add_argument("--weights", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--config", help="darknet .cfg (yolov3/yolov4 custom models)")
    e.add_argument("--exp", help="YOLOX experiment file (custom models)")
    e.add_argument("--names", help="class names file (one per line)")
    e.add_argument("--opset", type=int, default=17)
    e.add_argument("--fixed-size", action="store_true")
    e.add_argument("--force-fixed-size", action="store_true")
    e.add_argument("--no-verify", action="store_true")
    e.add_argument("--allow-partial", action="store_true")
    e.add_argument("--half", action="store_true")
    e.add_argument("--device", default="auto")

    s = sub.add_parser("serve", help="serve a model or ODII bundle over HTTP")
    s.add_argument("model", metavar="MODEL_OR_BUNDLE")
    s.add_argument("--weights", help="model weights (required for non-bundle models)")
    s.add_argument("--config", help="darknet .cfg (yolov3/yolov4 custom models)")
    s.add_argument("--exp", help="YOLOX experiment file (custom models)")
    s.add_argument("--names", help="class names file (one per line)")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--max-concurrency", type=int, default=4)
    s.add_argument("--no-warmup", action="store_true")
    s.add_argument("--device", default="auto")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "models":
        print(_models_table())
        return 0
    import odii

    if args.cmd == "export":
        kw = {}
        if args.config:
            kw["config"] = args.config
        if args.exp:
            kw["exp"] = args.exp
        if args.fixed_size:
            kw["fixed_size"] = True
        try:
            det = odii.load(
                args.model,
                weights=args.weights,
                device=args.device,
                class_names=args.names,
                **kw,
            )
            out_path = odii.export(
                det,
                args.out,
                opset=args.opset,
                half=args.half,
                verify=not args.no_verify,
                force_fixed_size=args.force_fixed_size,
                allow_partial=args.allow_partial,
            )
        except (KeyError, FileNotFoundError, ValueError, ImportError) as e:
            print(f"error: {e.args[0] if isinstance(e, KeyError) else e}", file=sys.stderr)
            return 2
        print(out_path)
        return 0

    if args.cmd == "serve":
        import importlib

        serve_mod = importlib.import_module("odii.runtime.serve")

        bundle_path = Path(args.model)
        is_bundle = bundle_path.is_dir() and (bundle_path / "odii.json").is_file()
        serve_info = None
        try:
            if is_bundle:
                m = json.loads((bundle_path / "odii.json").read_text(encoding="utf-8"))
                serve_info = {
                    "model_name": m.get("model_name"),
                    "onnx_sha256": m.get("onnx_sha256"),
                    "partial": m.get("partial", False),
                }
                det = odii.load(args.model)
            else:
                kw = {}
                if args.config:
                    kw["config"] = args.config
                if args.exp:
                    kw["exp"] = args.exp
                det = odii.load(
                    args.model,
                    weights=args.weights,
                    device=args.device,
                    class_names=args.names,
                    **kw,
                )
            serve_mod.serve(
                det,
                host=args.host,
                port=args.port,
                max_concurrency=args.max_concurrency,
                warmup=not args.no_warmup,
                info=serve_info,
            )
        except (KeyError, FileNotFoundError, ValueError, ImportError) as e:
            print(f"error: {e.args[0] if isinstance(e, KeyError) else e}", file=sys.stderr)
            return 2
        return 0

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
