"""`odii` command line: models, predict, export, serve, diff, bench, eval, compare, track,
ui, setup.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from collections import Counter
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


_NAMES_HELP = ("class names: a data.yaml, a file with one name per line, "
               "or the names separated by commas")
_SIZE_HELP = "input size in pixels, if the model was trained at another one than the default"
_WEIGHTS_HELP = "model weights, when MODEL is a name rather than a path"
_MODEL_HELP = "model name (see `odii models`) or the path of a trained model"


def _load_options(args) -> dict:
    """The options of odii.load that are only passed when given."""
    options = {k: getattr(args, k, None) for k in ("config", "exp", "size")}
    options = {k: v for k, v in options.items() if v is not None}
    if args.trust:
        options["trust"] = True
    return options


def _default_host() -> str:
    """``ODII_HOST``, which the Docker images set, else this computer only."""
    return os.environ.get("ODII_HOST") or "127.0.0.1"


def _allowed_hosts() -> list[str]:
    return [h.strip() for h in os.environ.get("ODII_ALLOWED_HOSTS", "").split(",") if h.strip()]


def _serve_identity(model: str, weights: str | None) -> dict:
    """The model's name and the hash of the file being served, for ``odii serve``'s trace.

    A bundle is refused when ``model.onnx`` isn't the file ``odii.json`` was written for.
    A model without a single file, such as a Hugging Face ID, has no hash.
    """
    from .weights import file_sha256, model_sha256

    root = Path(model)
    if weights is None and (root / "odii.json").is_file():
        manifest_path = root / "odii.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        onnx_path = root / manifest.get("onnx_filename", "model.onnx")
        exists = onnx_path.is_file()
        expected = manifest.get("onnx_sha256")
        if exists and expected and file_sha256(onnx_path) != expected:
            raise ValueError(
                f"{onnx_path} doesn't match the hash in odii.json, so it was changed or "
                "replaced after export. Export the bundle again."
            )
        return {
            "model_name": manifest.get("model_name"),
            "model_sha256": model_sha256(onnx_path) if exists else None,
            # class names, thresholds and pre/post settings live here, not in the model
            "manifest_sha256": file_sha256(manifest_path),
            "onnx_sha256": expected,
            "partial": manifest.get("partial", False),
        }
    path = Path(weights or model)
    return {"model_name": root.name, "model_sha256": model_sha256(path) if path.is_file() else None}


def build_parser() -> argparse.ArgumentParser:
    from .pipeline import parse_names

    p = argparse.ArgumentParser(prog="odii", description="Object Detection Inference Interface")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("models", help="list available models")
    q = sub.add_parser("predict", help="run a model on an image")
    q.add_argument("model", help=_MODEL_HELP)
    q.add_argument("image")
    q.add_argument("--weights", help=_WEIGHTS_HELP)
    q.add_argument("--config", help="darknet .cfg (yolov3/yolov4 custom models)")
    q.add_argument("--exp", help="YOLOX experiment file (custom models)")
    q.add_argument("--names", type=parse_names, metavar="NAMES", help=_NAMES_HELP)
    q.add_argument("--size", type=int, help=_SIZE_HELP)
    q.add_argument("--conf", type=float,
                   help="score threshold (default: the bundle's or the model's own value)")
    q.add_argument("--iou", type=float,
                   help="NMS IoU threshold (default: the bundle's or the model's own value)")
    q.add_argument("--device", default="auto")
    q.add_argument("--save", help="write an annotated image here")
    q.add_argument("--json", action="store_true", help="print detections as JSON")
    q.add_argument("--trust", action="store_true",
                   help="allow pickled checkpoints, which can run code; only for files you trust")

    e = sub.add_parser("export", help="export a model to a self-contained ODII ONNX bundle")
    e.add_argument("model", help=_MODEL_HELP)
    e.add_argument("--weights", help=_WEIGHTS_HELP)
    e.add_argument("--out", required=True)
    e.add_argument("--config", help="darknet .cfg (yolov3/yolov4 custom models)")
    e.add_argument("--exp", help="YOLOX experiment file (custom models)")
    e.add_argument("--names", type=parse_names, metavar="NAMES", help=_NAMES_HELP)
    e.add_argument("--size", type=int, help=_SIZE_HELP)
    e.add_argument("--opset", type=int, default=17)
    e.add_argument("--fixed-size", action="store_true",
                   help="load the model with a fixed input size (fixed_size=True) before export")
    e.add_argument("--force-fixed-size", action="store_true",
                   help="export a variable-size model at a fixed size; results may differ slightly")
    e.add_argument("--no-verify", action="store_true",
                   help="skip the check that the ONNX model matches PyTorch")
    e.add_argument("--verify-image", action="append",
                   help="image used for the ONNX parity check (repeatable)")
    e.add_argument("--allow-partial", action="store_true")
    e.add_argument("--half", action="store_true")
    e.add_argument("--device", default="auto")
    e.add_argument("--trust", action="store_true",
                   help="allow pickled checkpoints, which can run code; only for files you trust")

    s = sub.add_parser("serve", help="serve a model or ODII bundle over HTTP")
    s.add_argument("model", metavar="MODEL_OR_BUNDLE")
    s.add_argument("--weights", help=_WEIGHTS_HELP)
    s.add_argument("--config", help="darknet .cfg (yolov3/yolov4 custom models)")
    s.add_argument("--exp", help="YOLOX experiment file (custom models)")
    s.add_argument("--names", type=parse_names, metavar="NAMES", help=_NAMES_HELP)
    s.add_argument("--size", type=int, help=_SIZE_HELP)
    s.add_argument("--host", default=_default_host(),
                   help="interface to bind (default: %(default)s, or ODII_HOST; "
                        "0.0.0.0 accepts remote clients)")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--max-concurrency", type=int, default=4)
    s.add_argument("--no-warmup", action="store_true")
    s.add_argument("--log", metavar="FILE",
                   help="append one JSON line per prediction request to this file")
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
        d.add_argument(f"--{side}-size", type=int, help=_SIZE_HELP)
    d.add_argument("--names", type=parse_names, metavar="NAMES", help=_NAMES_HELP)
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
    b.add_argument("--weights", help=_WEIGHTS_HELP)
    b.add_argument("--config", help="darknet .cfg (yolov3/yolov4 custom models)")
    b.add_argument("--exp", help="YOLOX experiment file (custom models)")
    b.add_argument("--names", type=parse_names, metavar="NAMES", help=_NAMES_HELP)
    b.add_argument("--size", type=int, help=_SIZE_HELP)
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
                   help="COCO .json, YOLO data.yaml, a YOLO or Pascal VOC folder, or voc2007 "
                        "to download the VOC2007 test set (430 MB)")
    v.add_argument("--weights", help=_WEIGHTS_HELP)
    v.add_argument("--config", help="darknet .cfg (yolov3/yolov4 custom models)")
    v.add_argument("--exp", help="YOLOX experiment file (custom models)")
    v.add_argument("--names", type=parse_names, metavar="NAMES", help=_NAMES_HELP)
    v.add_argument("--size", type=int, help=_SIZE_HELP)
    v.add_argument("--images", help="folder with the images of a COCO .json "
                                    "(default: the json's own folder)")
    v.add_argument("--split", help="split to evaluate (default: val for YOLO; test for VOC, "
                                   "or val if it has no test list)")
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

    c = sub.add_parser("compare", help="measure accuracy and speed of several models")
    c.add_argument("data", metavar="DATA",
                   help="COCO .json, YOLO data.yaml, a YOLO or Pascal VOC folder, or voc2007 "
                        "to download the VOC2007 test set (430 MB)")
    c.add_argument("models", metavar="MODEL", nargs="+",
                   help="the path of a trained model, .onnx file or bundle, NAME=WEIGHTS, or an "
                        "RF-DETR or D-FINE name, which downloads its own weights. Options of one "
                        "model follow it: best.pth,names=data.yaml,size=512 (also config= and exp=)")
    c.add_argument("--out", default="comparison",
                   help="folder for the results; run again with the same folder to continue "
                        "(default: %(default)s)")
    c.add_argument("--export", action="store_true",
                   help="also export each PyTorch model to ONNX and measure it")
    c.add_argument("--images", help="folder with the images of a COCO .json "
                                    "(default: the json's own folder)")
    c.add_argument("--split", help="split to evaluate (default: val for YOLO; test for VOC, "
                                   "or val if it has no test list)")
    c.add_argument("--limit", type=int, help="use N random images (fixed seed), for a quick look")
    c.add_argument("--batch-size", type=int, default=8,
                   help="images per detector call when measuring accuracy (default: %(default)s)")
    c.add_argument("--runs", type=int, default=50, help="timed runs (default: %(default)s)")
    c.add_argument("--device", default="auto")
    c.add_argument("--trust", action="store_true",
                   help="allow pickled checkpoints, which can run code; only for files you trust")

    t = sub.add_parser("track", help="detect and follow objects in a video, folder or camera")
    t.add_argument("model", metavar="MODEL_OR_BUNDLE")
    t.add_argument("source", metavar="SOURCE",
                   help="video, image folder, glob, URL, or camera index such as 0")
    t.add_argument("--weights", help=_WEIGHTS_HELP)
    t.add_argument("--config", help="darknet .cfg (yolov3/yolov4 custom models)")
    t.add_argument("--exp", help="YOLOX experiment file (custom models)")
    t.add_argument("--names", type=parse_names, metavar="NAMES", help=_NAMES_HELP)
    t.add_argument("--size", type=int, help=_SIZE_HELP)
    t.add_argument("--tracker", choices=("bytetrack", "cbiou", "botsort"), default="bytetrack",
                   help="default: %(default)s; botsort corrects for camera motion")
    t.add_argument("--conf", type=float,
                   help="score that starts or holds a strong track "
                        "(default: 0.5 for D-FINE, else 0.4)")
    t.add_argument("--iou", type=float, help="NMS IoU threshold")
    t.add_argument("--lost-seconds", type=float,
                   help="drop a track unseen for this long (default: 1)")
    t.add_argument("--fps", type=float,
                   help="frame rate assumed for image folders when tracking, and written by "
                        "--save for sources that report none (default: 30)")
    t.add_argument("--drop-frames", action="store_true",
                   help="skip to the newest frame when the detector is slower than the source; "
                        "for live streams: always on for cameras and rtsp, refused for "
                        "local files")
    t.add_argument("--batch-size", type=int, default=1)
    t.add_argument("--max-frames", type=int)
    t.add_argument("--classes", help="comma-separated class names to track")
    t.add_argument("--class-group", action="append", metavar="NAMES",
                   help="comma-separated classes that can share a track, such as "
                        "car,truck,bus; repeat for more groups, or give all")
    t.add_argument("--save", help="write an annotated video here (.mp4, .mov, .m4v, .avi, .mkv)")
    t.add_argument("--json", metavar="FILE",
                   help="write one JSON line per frame here; - for stdout")
    t.add_argument("--device", default="auto")
    t.add_argument("--trust", action="store_true",
                   help="allow pickled checkpoints, which can run code; only for files you trust")

    u = sub.add_parser("ui", help="launch the local ODII Studio web interface")
    u.add_argument(
        "models",
        nargs="*",
        metavar="MODEL_OR_BUNDLE",
        help="optional model(s), bundle directory, or .onnx file to pre-load "
             "(pass multiple names/paths to load several models; per-model options like "
             "yolox-s=weights/yolox_s.pth or best.pth,names=data.yaml,size=512 also work)",
    )
    u.add_argument("--weights", help=_WEIGHTS_HELP)
    u.add_argument("--config", help="darknet .cfg (yolov3/yolov4 custom models)")
    u.add_argument("--exp", help="YOLOX experiment file (custom models)")
    u.add_argument("--names", type=parse_names, metavar="NAMES", help=_NAMES_HELP)
    u.add_argument("--size", type=int, help=_SIZE_HELP)
    u.add_argument("--device", default="auto")
    u.add_argument("--trust", action="store_true",
                   help="allow pickled checkpoints, which can run code; only for files you trust")
    u.add_argument("--host", default=_default_host(),
                   help="interface to bind (default: %(default)s, or ODII_HOST)")
    u.add_argument("--allowed-host", action="append", metavar="NAME",
                   help="answer only to this host name, besides localhost (repeatable; "
                        "default: ODII_ALLOWED_HOSTS)")
    u.add_argument("--port", type=int, default=7860)
    u.add_argument("--no-open", action="store_true",
                   help="do not open the browser automatically")
    u.add_argument("--samples-dir", help="extra directory to scan for sample images/videos")
    u.add_argument("--weights-dir",
                   help="extra directory to scan for local weights "
                        "(./weights and ./output are detected automatically)")

    s = sub.add_parser("setup", help="install optional model runtimes and tools")
    s.add_argument("--onnx", action="store_true", help="ONNX models and exported bundles")
    s.add_argument("--torch", action="store_true", help="YOLO, Faster R-CNN, and custom PyTorch")
    s.add_argument("--detr", action="store_true", help="RF-DETR and D-FINE (includes PyTorch)")
    s.add_argument("--export", action="store_true", help="export models to ONNX")
    s.add_argument("--eval", action="store_true", help="measure accuracy / mAP")
    s.add_argument("--supervision", action="store_true", help="supervision conversion")
    s.add_argument("--all", action="store_true", help="select all optional groups above")
    s.add_argument("--check", action="store_true", help="show install status without installing")
    s.add_argument("--print", action="store_true",
                   help="print the install command without running it")
    s.add_argument("-y", "--yes", action="store_true",
                   help="install selected options without prompting")
    return p


def _load(name, *, weights, config, exp, names, device, size=None, trust=False):
    """Load a model by name or path, passing only the options that were given."""
    import odii

    kw = {k: v for k, v in (("config", config), ("exp", exp), ("size", size)) if v is not None}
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
            size=getattr(args, f"{side}_size"),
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

    try:
        batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    except ValueError:
        raise ValueError(
            f"--batch-sizes takes whole numbers such as 1,4,8, got {args.batch_sizes!r}"
        ) from None
    images = _expand_images(args.image) if args.image else None
    det = _load(args.model, weights=args.weights, config=args.config, exp=args.exp,
                names=args.names, size=args.size,
                device=args.device, trust=args.trust)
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


_HOTCOCO_HINT = 'evaluation needs hotcoco; install with `pip install "pyodii[eval]"`'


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
                names=args.names, size=args.size,
                device=args.device, trust=args.trust)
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


def _cmd_compare(args) -> int:
    import importlib.util

    import odii

    from .eval.compare import compare_models, parse_models, to_markdown

    if importlib.util.find_spec("hotcoco") is None:
        raise ImportError(_HOTCOCO_HINT)
    if args.export and importlib.util.find_spec("onnx") is None:
        raise ImportError('--export needs onnx; install with `pip install "pyodii[export]"`')
    if args.runs < 1:
        raise ValueError(f"--runs must be at least 1, got {args.runs}")
    models = parse_models(args.models)
    ds = odii.load_dataset(args.data, images_dir=args.images, split=args.split)
    if args.limit is not None:
        ds = ds.subset(args.limit)

    def load(spec):
        kw = dict(spec.options)
        if args.trust and not spec.is_file:
            kw["trust"] = True
        return odii.load(spec.target, weights=spec.weights, device=args.device, **kw)

    tty = sys.stderr.isatty()

    def progress(done: int, total: int) -> None:
        _eval_progress(done, total)
        if done == total:
            print(file=sys.stderr)

    doc = compare_models(
        models, ds, args.out, load=load, export=args.export, batch_size=args.batch_size,
        runs=args.runs, log=lambda text: print(text, file=sys.stderr, flush=True),
        progress=progress if tty else None,
    )
    print(to_markdown(doc), end="")
    print(f"results: {args.out}", file=sys.stderr)
    return 1 if doc["failed"] else 0


_FOURCC = {".mp4": "mp4v", ".mov": "mp4v", ".m4v": "mp4v", ".avi": "MJPG", ".mkv": "mp4v"}


def _source_files(source) -> list[Path]:
    """Local files a track source reads, so that no output is written over one."""
    import glob

    if not isinstance(source, str):
        return []
    path = Path(source)
    if path.is_file():
        return [path]
    if path.is_dir():
        return [p for p in path.iterdir() if p.is_file()]
    return [Path(p) for p in glob.glob(source) if Path(p).is_file()]


def _check_outputs(args, source) -> None:
    if args.save and Path(args.save).suffix.lower() not in _FOURCC:
        raise ValueError(f"--save needs a {', '.join(_FOURCC)} file, got {args.save!r}")
    outputs = [Path(p) for p in (args.save, args.json) if p and p != "-"]
    if len(outputs) == 2 and outputs[0].resolve() == outputs[1].resolve():
        raise ValueError("--save and --json must be different files")
    inputs = _source_files(source)
    for out in outputs:
        if out.exists() and any(out.samefile(p) for p in inputs):
            raise ValueError(f"Refusing to write over the input file {out}")


def _source_fps(source) -> float | None:
    """Frame rate a video or camera reports, or None."""
    from .io.stream import _LIVE_PREFIXES, _VIDEO_EXTS

    local = isinstance(source, str) and not source.lower().startswith(_LIVE_PREFIXES)
    if local and not (Path(source).is_file() and Path(source).suffix.lower() in _VIDEO_EXTS):
        return None
    import cv2

    cap = cv2.VideoCapture(source)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    return fps if 0 < fps <= 1000 else None  # NaN and backend placeholders fail this


_MAX_FILL_SECONDS = 5  # the most one gap between dropped frames is padded in --save


class _TimedWriter:
    """Writes frames so that a video with dropped frames still plays at real speed."""

    def __init__(self, writer, fps: float):
        self.writer, self.fps = writer, fps
        self.start, self.written, self.previous = None, 0, None

    def write(self, image, timestamp: float | None) -> None:
        """Write ``image``; with a timestamp, keep the frame count in step with elapsed time."""
        if timestamp is None:
            self.writer.write(image)
            return
        if self.start is None:
            self.start = timestamp
        gap = round((timestamp - self.start) * self.fps) + 1 - self.written
        previous, self.previous = self.previous, image
        if gap <= 0:  # the source is faster than the video
            return
        fill = gap - 1
        cap = round(_MAX_FILL_SECONDS * self.fps)
        if fill > cap:
            fill = cap
            self.start = timestamp - (self.written + fill) / self.fps  # don't catch up later
        for _ in range(fill):  # the previous frame, so objects don't appear early
            self.writer.write(previous)
        self.writer.write(image)
        self.written += fill + 1

    def release(self) -> None:
        self.writer.release()


def _cmd_track(args) -> int:
    # with --json -, stdout carries the JSON lines and nothing else
    stdout = sys.stdout
    if args.json != "-":
        return _track(args, stdout)
    with contextlib.redirect_stdout(sys.stderr):
        return _track(args, stdout)


def _track(args, stdout) -> int:
    import cv2
    import numpy as np

    import odii

    from .io.stream import _classify_source
    from .pipeline import Pipeline, _display_image

    source = args.source
    if source.isdigit() and not Path(source).exists():
        source = int(source)
    kind = _classify_source(source)
    if kind == "path" and not Path(source).exists():
        raise FileNotFoundError(f"Source not found: {source}")
    if args.drop_frames and kind != "live":
        raise ValueError("--drop-frames is for live streams: local files are read faster than "
                         "they play, so nearly every frame would be skipped")
    _check_outputs(args, source)
    camera = isinstance(source, int) or str(source).lower().startswith("rtsp://")
    drop = camera or args.drop_frames
    if drop and args.batch_size > 1:
        why = "cameras and rtsp always drop frames" if camera else "--drop-frames is on"
        raise ValueError(f"--batch-size must be 1 here: {why}, and a batch would wait "
                         "for frames that are being dropped")

    det = _load(args.model, weights=args.weights, config=args.config, exp=args.exp,
                names=args.names, size=args.size,
                device=args.device, trust=args.trust)
    if args.classes is not None:
        if not isinstance(det, Pipeline):
            raise ValueError(f"--classes needs an ODII Pipeline, got {type(det).__name__}")
        wanted = [c.strip() for c in args.classes.split(",") if c.strip()]
        unknown = [c for c in wanted if c not in det.class_names]
        if unknown or not wanted:
            raise ValueError(f"Unknown class in --classes {args.classes!r}. "
                             f"Known classes: {', '.join(det.class_names)}")
        det.classes = wanted
    groups = None
    if args.class_group is not None:
        groups = [[c.strip() for c in g.split(",") if c.strip()] for g in args.class_group]
        if groups == [["all"]]:
            groups = "all"
    frames = odii.track(det, source, tracker=args.tracker, conf=args.conf, iou=args.iou,
                        lost_seconds=args.lost_seconds, fps=args.fps,
                        batch_size=args.batch_size, max_frames=args.max_frames,
                        drop_frames=drop, class_groups=groups)
    fps = None
    if args.save:  # a camera or rtsp stream is not opened a second time just to ask
        fps = (None if camera else _source_fps(source)) or args.fps or 30.0

    count, latencies, tracks = 0, [], {}
    writer, size, lines, interrupted = None, None, None, False

    def _open_json():
        if args.json == "-":
            return stdout
        _make_parent(args.json)
        return open(args.json, "w", encoding="utf-8")

    try:
        for frame in frames:
            found = frame.detections
            line = None
            if args.json:
                lines = lines or _open_json()
                line = json.dumps({"index": frame.index, "source": frame.source,
                                   "timestamp": frame.timestamp, **found.to_dict()})
            if args.save:
                image = found.plot(_display_image(det, frame.image))
                if writer is None:
                    size = (image.shape[1], image.shape[0])
                    _make_parent(args.save)
                    fourcc = cv2.VideoWriter_fourcc(*_FOURCC[Path(args.save).suffix.lower()])
                    opened = cv2.VideoWriter(args.save, fourcc, fps, size)
                    if not opened.isOpened():
                        raise ValueError(f"Could not open a video writer for {args.save}")
                    writer = _TimedWriter(opened, fps)
                if (image.shape[1], image.shape[0]) != size:
                    image = cv2.resize(image, size)
                writer.write(image, frame.timestamp if drop else None)
            # counted before the JSON line: flushing it can block, and Ctrl+C then lands there
            count += 1
            latencies.append(frame.latency_ms)
            for track_id, name in zip(found.track_ids.tolist(), found.labels()):
                tracks.setdefault(track_id, Counter())[name] += 1
            if line is not None:
                print(line, file=lines, flush=True)
        if args.json and lines is None:
            lines = _open_json()  # no frames: an empty file, not a stale one
    except KeyboardInterrupt:
        interrupted = True
    finally:
        if hasattr(frames, "close"):
            frames.close()
        if writer is not None:
            writer.release()
        if lines is not None and lines is not stdout:
            lines.close()

    if count == 0 and not interrupted and args.max_frames != 0:
        raise ValueError(f"No frames could be read from {args.source}")
    out = sys.stderr if args.json == "-" else stdout
    print(f"frames: {count}", file=out)
    # a track whose label changes (--class-group) counts once, under its most frequent one
    totals = Counter(labels.most_common(1)[0][0] for labels in tracks.values())
    per_class = ", ".join(f"{name} {n}" for name, n in sorted(totals.items()))
    print(f"tracks: {len(tracks)}" + (f" ({per_class})" if per_class else ""), file=out)
    if latencies:
        print(f"median detector time: {np.median(latencies):.1f} ms", file=out)
    # Ctrl+C is how a live source is meant to stop; elsewhere the output is incomplete
    return 130 if interrupted and kind != "live" else 0


def _load_ui_model(spec_text: str, args, *, allow_cli_weights: bool) -> dict:
    from .eval.compare import _split_options
    from .registry import default_weights

    model_text, inline_opts_tuple = _split_options(spec_text)
    inline_opts = dict(inline_opts_tuple)
    if not Path(model_text).exists() and "=" in model_text:
        name, _, inline_weights = model_text.partition("=")
        if not name or not inline_weights:
            raise ValueError(
                f"{spec_text!r}: expected NAME=WEIGHTS, such as yolox-s=weights/yolox_s.pth"
            )
        target, weights = name, inline_weights
    else:
        target = model_text
        weights = args.weights if allow_cli_weights else None

    if weights is None:
        weights = default_weights(target)

    config = inline_opts.get("config", args.config)
    exp = inline_opts.get("exp", args.exp)
    size = inline_opts.get("size", args.size)
    names = inline_opts.get("class_names", args.names)
    if isinstance(names, tuple):
        names = list(names)

    det = _load(
        target,
        weights=weights,
        config=config,
        exp=exp,
        names=names,
        size=size,
        device=args.device,
        trust=args.trust,
    )
    opts = {
        k: v
        for k, v in {"config": config, "exp": exp, "size": size, "names": names}.items()
        if v is not None
    }
    return {
        "detector": det,
        "target": target,
        "weights": weights,
        "device": args.device,
        "options": opts,
    }


def _cmd_ui(args) -> int:
    import importlib

    ui_mod = importlib.import_module("odii.ui.server")
    try:
        if len(args.models) > 1 and args.weights is not None:
            raise ValueError(
                "--weights applies to a single model; when loading multiple models, "
                "attach weights per model like yolox-s=weights/yolox_s.pth"
            )
        loaded = [
            _load_ui_model(spec, args, allow_cli_weights=(len(args.models) == 1))
            for spec in args.models
        ]
        serve_kwargs = {
            "host": args.host,
            "port": args.port,
            "open_browser": not args.no_open,
            "samples_dir": args.samples_dir,
            "weights_dir": args.weights_dir,
            "allowed_hosts": args.allowed_host or _allowed_hosts(),
        }
        if not loaded:
            serve_kwargs.update(
                initial_detector=None,
                initial_target=None,
                initial_weights=None,
                initial_device=args.device,
                initial_options={**_load_options(args), "names": args.names},
            )
        else:
            first = loaded[0]
            serve_kwargs.update(
                initial_detector=first["detector"],
                initial_target=first["target"],
                initial_weights=first["weights"],
                initial_device=first["device"],
                initial_options=first["options"],
            )
            if len(loaded) > 1:
                serve_kwargs["initial_models"] = loaded[1:]
        ui_mod.serve_ui(**serve_kwargs)
    except (KeyError, FileNotFoundError, ValueError, ImportError, OSError) as e:
        print(f"error: {e.args[0] if isinstance(e, KeyError) else e}", file=sys.stderr)
        return 2
    return 0


def main(argv=None) -> int:
    try:
        return _main(argv)
    except ImportError as e:
        from . import _opencv

        message = _opencv.explain(e)
        if message is None:
            raise
        print(f"error: {message}", file=sys.stderr)
        return 2


def _main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "models":
        print(_models_table())
        return 0
    if args.cmd == "setup":
        from ._setup import run_setup

        return run_setup(args)
    import odii

    if args.cmd in ("diff", "bench", "eval", "compare", "track", "ui"):
        handlers = {"diff": _cmd_diff, "bench": _cmd_bench, "eval": _cmd_eval,
                    "compare": _cmd_compare, "track": _cmd_track, "ui": _cmd_ui}
        errors = (KeyError, FileNotFoundError, ValueError, ImportError)
        if args.cmd in ("eval", "compare", "track", "ui"):  # unreadable or unwritable files are usage errors
            errors += (OSError,)
        try:
            return handlers[args.cmd](args)
        except errors as e:
            print(f"error: {e.args[0] if isinstance(e, KeyError) else e}", file=sys.stderr)
            return 2

    if args.cmd == "export":
        kw = _load_options(args)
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
                verify_images=(
                    _expand_images(args.verify_image) if args.verify_image else None
                ),
                allow_partial=args.allow_partial,
                model_name=Path(args.model).name,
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

        try:
            bundle_path = Path(args.model)
            is_bundle = bundle_path.is_dir() and (bundle_path / "odii.json").is_file()
            serve_info = _serve_identity(args.model, None if is_bundle else args.weights)
            if is_bundle:
                kw = _load_options(args)
                if args.device != "auto":
                    kw["device"] = args.device
                if args.names is not None:
                    kw["class_names"] = args.names
                det = odii.load(args.model, **kw)
            else:
                kw = _load_options(args)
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
                log_path=args.log,
            )
        except (KeyError, FileNotFoundError, ValueError, ImportError, OSError) as e:
            print(f"error: {e.args[0] if isinstance(e, KeyError) else e}", file=sys.stderr)
            return 2
        return 0

    from odii.pipeline import _display_image, _load_for

    kw = _load_options(args)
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
