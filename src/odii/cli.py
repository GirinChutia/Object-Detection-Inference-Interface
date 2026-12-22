"""`odii` command line: models, predict, export, serve, diff, bench, eval."""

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
    q.add_argument("--trust", action="store_true",
                   help="allow pickled checkpoints, which can run code; only for files you trust")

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
    e.add_argument("--verify-image", action="append",
                   help="image used for the ONNX parity check (repeatable)")
    e.add_argument("--allow-partial", action="store_true")
    e.add_argument("--half", action="store_true")
    e.add_argument("--device", default="auto")
    e.add_argument("--trust", action="store_true",
                   help="allow pickled checkpoints, which can run code; only for files you trust")

    s = sub.add_parser("serve", help="serve a model or ODII bundle over HTTP")
    s.add_argument("model", metavar="MODEL_OR_BUNDLE")
    s.add_argument("--weights", help="model weights (required for non-bundle models)")
    s.add_argument("--config", help="darknet .cfg (yolov3/yolov4 custom models)")
    s.add_argument("--exp", help="YOLOX experiment file (custom models)")
    s.add_argument("--names", help="class names file (one per line)")
    s.add_argument("--host", default="127.0.0.1",
                   help="interface to bind (default: %(default)s, local only; "
                        "use --host 0.0.0.0 in a container or to accept remote clients)")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--max-concurrency", type=int, default=4)
    s.add_argument("--no-warmup", action="store_true")
    s.add_argument("--device", default="auto")
    s.add_argument("--trust", action="store_true",
                   help="allow pickled checkpoints, which can run code; only for files you trust")

    d = sub.add_parser("diff", help="compare two models or bundles on the same images")
    d.add_argument("baseline", metavar="BASELINE", help="model name or bundle directory")
    d.add_argument("candidate", metavar="CANDIDATE", help="model name or bundle directory")
    d.add_argument("images", nargs="+", help="image files or directories")
    for side in ("baseline", "candidate"):
        d.add_argument(f"--{side}-weights")
        d.add_argument(f"--{side}-config")
        d.add_argument(f"--{side}-exp")
    d.add_argument("--names", help="class names file (one per line)")
    d.add_argument("--conf", type=float)
    d.add_argument("--iou", type=float)
    d.add_argument("--iou-match", type=float, default=0.5)
    d.add_argument("--report", help="write a single-file HTML report here")
    d.add_argument("--assert-no-regression", action="store_true",
                   help="exit 1 if the candidate breaches the default parity thresholds")
    d.add_argument("--device", default="auto")
    d.add_argument("--baseline-trust", action="store_true",
                   help="allow pickled checkpoints, which can run code; only for files you trust")
    d.add_argument("--candidate-trust", action="store_true",
                   help="allow pickled checkpoints, which can run code; only for files you trust")

    b = sub.add_parser("bench", help="profile latency and memory of a model or bundle")
    b.add_argument("model", metavar="MODEL_OR_BUNDLE")
    b.add_argument("--weights", help="model weights (required for non-bundle models)")
    b.add_argument("--config", help="darknet .cfg (yolov3/yolov4 custom models)")
    b.add_argument("--exp", help="YOLOX experiment file (custom models)")
    b.add_argument("--names", help="class names file (one per line)")
    b.add_argument("--image", action="append", help="input image (repeatable)")
    b.add_argument("--batch-sizes", default="1", help="comma-separated, e.g. 1,4,8")
    b.add_argument("--runs", type=int, default=50)
    b.add_argument("--warmup", type=int, default=5)
    b.add_argument("--enhancer", choices=("tta", "tiled"), help="profile behind an enhancer")
    b.add_argument("--out", help="write JSON results here")
    b.add_argument("--device", default="auto")
    b.add_argument("--trust", action="store_true",
                   help="allow pickled checkpoints, which can run code; only for files you trust")

    v = sub.add_parser("eval", help="measure accuracy (mAP) on a labelled dataset")
    v.add_argument("model", metavar="MODEL_OR_BUNDLE")
    v.add_argument("data", metavar="DATA",
                   help="COCO .json, YOLO data.yaml, or a dataset folder with one data.yaml")
    v.add_argument("--weights", help="model weights (required for non-bundle models)")
    v.add_argument("--config", help="darknet .cfg (yolov3/yolov4 custom models)")
    v.add_argument("--exp", help="YOLOX experiment file (custom models)")
    v.add_argument("--names", help="class names file (one per line)")
    v.add_argument("--images", help="folder with the images of a COCO .json "
                                    "(default: the json's own folder)")
    v.add_argument("--split", default="val", help="YOLO split to evaluate (default: %(default)s)")
    v.add_argument("--limit", type=int, help="evaluate N random images (fixed seed)")
    v.add_argument("--conf", type=float, default=0.001,
                   help="score threshold for mAP; keep it low (default: %(default)s)")
    v.add_argument("--iou", type=float, default=0.65,
                   help="NMS IoU threshold (default: %(default)s)")
    v.add_argument("--operating-conf", type=float, default=0.5,
                   help="confidence for precision, recall and F1 (default: %(default)s)")
    v.add_argument("--batch-size", type=int, default=8, help="images per detector call "
                                                             "(default: %(default)s)")
    v.add_argument("--enhancer", choices=("tta", "tiled"), help="evaluate behind an enhancer")
    v.add_argument("--save-predictions", metavar="FILE",
                   help="save the raw predictions, for --baseline-predictions later")
    v.add_argument("--baseline-predictions", metavar="FILE",
                   help="compare with a predictions file saved on the same dataset")
    v.add_argument("--max-ap-drop", type=float, metavar="X",
                   help="exit 1 if AP drops by more than X AP points, on the 0-100 scale the "
                        "report prints (1.5 means 1.5 points, not 1.5%%). "
                        "Needs --baseline-predictions")
    v.add_argument("--out", help="write the JSON report here")
    v.add_argument("--json", action="store_true",
                   help="print the report as JSON instead of markdown")
    v.add_argument("--device", default="auto")
    v.add_argument("--trust", action="store_true",
                   help="allow pickled checkpoints, which can run code; only for files you trust")
    return p


def _load(name, *, weights, config, exp, names, device, trust=False):
    """Load a bundle directory or a registered model for diff/bench."""
    import odii

    if Path(name).is_dir() and (Path(name) / "odii.json").is_file():
        return odii.load(name)
    kw = {k: v for k, v in (("config", config), ("exp", exp)) if v}
    if trust:
        kw["trust"] = True
    return odii.load(name, weights=weights, device=device, class_names=names, **kw)


def _expand_images(paths: list[str]) -> list[str]:
    from .io.stream import _IMAGE_EXTS

    out: list[str] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            out += sorted(str(c) for c in p.iterdir() if c.suffix.lower() in _IMAGE_EXTS)
        elif p.is_file():
            out.append(str(p))
        else:
            raise FileNotFoundError(f"Image not found: {p}")
    if not out:
        raise FileNotFoundError(f"No images found in: {', '.join(paths)}")
    return out


def _cmd_diff(args) -> int:
    import odii

    images = _expand_images(args.images)
    sides = {}
    for side in ("baseline", "candidate"):
        sides[side] = _load(
            getattr(args, side),
            weights=getattr(args, f"{side}_weights"),
            config=getattr(args, f"{side}_config"),
            exp=getattr(args, f"{side}_exp"),
            names=args.names,
            device=args.device,
            trust=getattr(args, f"{side}_trust"),
        )
        sides[side].warmup()
    report = odii.diff(
        sides["baseline"],
        sides["candidate"],
        images,
        conf=args.conf,
        iou=args.iou,
        iou_match=args.iou_match,
        stages=bool(args.report),
    )
    print(json.dumps(report.summary(), indent=2))
    if args.report:
        report.to_html(args.report)
        print(f"report: {args.report}", file=sys.stderr)
    if args.assert_no_regression:
        try:
            report.assert_no_regression()
        except AssertionError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    return 0


def _cmd_bench(args) -> int:
    import odii

    batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    images = _expand_images(args.image) if args.image else None
    det = _load(args.model, weights=args.weights, config=args.config, exp=args.exp,
                names=args.names, device=args.device, trust=args.trust)
    name = Path(args.model).name
    if args.enhancer:
        det = getattr(odii, args.enhancer)(det)
        name = f"{args.enhancer}({name})"
    if images is None:
        print("note: no --image given; timing a random frame (few or no detections)",
              file=sys.stderr)
    report = odii.bench({name: det}, images, batch_sizes=batch_sizes, runs=args.runs,
                        warmup=args.warmup)
    print(report.to_markdown(), end="")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.to_json() + "\n", encoding="utf-8")
    return 0


_HOTCOCO_HINT = 'evaluation needs hotcoco; install with `pip install "odii[eval]"`'


def _eval_progress(done: int, total: int) -> None:
    print(f"\revaluating {done}/{total} images", end="", file=sys.stderr, flush=True)


def _make_parent(path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def _write_text(path: str, text: str) -> None:
    _make_parent(path)
    Path(path).write_text(text, encoding="utf-8")


def _cmd_eval(args) -> int:
    import importlib.util

    import odii

    # Cheap checks first, so a bad option or a missing package fails before any inference.
    if args.max_ap_drop is not None:
        if args.baseline_predictions is None:
            raise ValueError("--max-ap-drop needs --baseline-predictions")
        if args.max_ap_drop < 0:
            raise ValueError(f"--max-ap-drop must be >= 0, got {args.max_ap_drop:g}")
    if importlib.util.find_spec("hotcoco") is None:
        raise ImportError(_HOTCOCO_HINT)
    ds = odii.load_dataset(args.data, images_dir=args.images, split=args.split)
    if args.limit is not None:
        ds = ds.subset(args.limit)
    baseline = None
    if args.baseline_predictions is not None:
        baseline = odii.evaluate_predictions(
            args.baseline_predictions, ds, operating_conf=args.operating_conf
        )

    det = _load(args.model, weights=args.weights, config=args.config, exp=args.exp,
                names=args.names, device=args.device, trust=args.trust)
    det.warmup()
    name = Path(args.model).name
    if args.enhancer:
        det = getattr(odii, args.enhancer)(det)
        name = f"{args.enhancer}({name})"
    tty = sys.stderr.isatty()
    report = odii.evaluate(
        det,
        ds,
        conf=args.conf,
        iou=args.iou,
        batch_size=args.batch_size,
        operating_conf=args.operating_conf,
        name=name,
        progress=_eval_progress if tty else None,
    )
    if tty:
        print(file=sys.stderr)
    if args.save_predictions:
        _make_parent(args.save_predictions)
        report.save_predictions(args.save_predictions)
        print(f"predictions: {args.save_predictions}", file=sys.stderr)

    comparison = None
    if baseline is not None:
        comparison = report.compare(baseline)

    doc = report.summary()
    if comparison is not None:
        doc["comparison"] = comparison.summary()
    text = json.dumps(doc, indent=2, allow_nan=False)
    if args.out:
        _write_text(args.out, text + "\n")
        print(f"report: {args.out}", file=sys.stderr)
    if args.json:
        print(text)
    else:
        print(report.to_markdown(), end="")
        if comparison is not None:
            print()
            print(comparison.to_markdown(), end="")

    if args.max_ap_drop is not None:
        delta = comparison.deltas.get("AP")
        try:
            comparison.assert_no_regression(max_ap_drop=args.max_ap_drop / 100.0)
        except AssertionError as e:
            if delta is None:
                print(f"error: {e}", file=sys.stderr)
            else:
                print(
                    f"error: AP dropped by {-delta * 100.0:.2f} points "
                    f"({comparison.baseline_name} -> {comparison.candidate_name}), more than "
                    f"--max-ap-drop {args.max_ap_drop:g}",
                    file=sys.stderr,
                )
            return 1
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "models":
        print(_models_table())
        return 0
    import odii

    if args.cmd in ("diff", "bench", "eval"):
        handlers = {"diff": _cmd_diff, "bench": _cmd_bench, "eval": _cmd_eval}
        errors = (KeyError, FileNotFoundError, ValueError, ImportError)
        if args.cmd == "eval":  # an unreadable baseline or folder is a usage error too
            errors += (OSError,)
        try:
            return handlers[args.cmd](args)
        except errors as e:
            print(f"error: {e.args[0] if isinstance(e, KeyError) else e}", file=sys.stderr)
            return 2

    if args.cmd == "export":
        kw = {}
        if args.config:
            kw["config"] = args.config
        if args.exp:
            kw["exp"] = args.exp
        if args.fixed_size:
            kw["fixed_size"] = True
        if args.trust:
            kw["trust"] = True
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
                verify_images=(
                    _expand_images(args.verify_image) if args.verify_image else None
                ),
                allow_partial=args.allow_partial,
            )
        except (KeyError, FileNotFoundError, ValueError, ImportError) as e:
            print(f"error: {e.args[0] if isinstance(e, KeyError) else e}", file=sys.stderr)
            return 2
        except AssertionError as e:
            print(f"error: ONNX parity check failed, no bundle was written. {e}", file=sys.stderr)
            return 1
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
                if args.trust:
                    kw["trust"] = True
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

    from odii.pipeline import _display_image, _load_for

    kw = {}
    if args.config:
        kw["config"] = args.config
    if args.exp:
        kw["exp"] = args.exp
    if args.trust:
        kw["trust"] = True
    try:
        det = odii.load(args.model, weights=args.weights, device=args.device,
                        class_names=args.names, **kw)
        img = _load_for(det, args.image)
        res = det(img, conf=args.conf, iou=args.iou)
    except (KeyError, FileNotFoundError, ValueError, ImportError) as e:
        print(f"error: {e.args[0] if isinstance(e, KeyError) else e}", file=sys.stderr)
        return 2
    if args.save:
        res.save(_display_image(det, img), args.save)
    if args.json:
        print(json.dumps(res.to_dict()))
    else:
        for box, score, name in zip(res.xyxy, res.scores, res.labels()):
            print(f"{name:<16} {score:.3f}  " + " ".join(f"{v:.0f}" for v in box))
        print(f"{len(res)} detections", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
