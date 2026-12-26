"""Accuracy and speed of several models on one dataset (``odii compare``).

Each result is saved as soon as it is ready, so an interrupted run continues where it stopped.
Never imports ``torch`` itself.
"""

from __future__ import annotations

import gc
import hashlib
import json
import re
import sys
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .dataset import EvalDataset

_COLUMNS = ("AP", "AP50", "APs", "APm", "APl")
_SPEED_IMAGES = 20


@dataclass(frozen=True)
class ModelSpec:
    """A model to compare: a registered name with weights, a bundle, or an ``.onnx`` file."""

    label: str
    target: str
    weights: str | None = None
    exported: bool = False
    options: tuple[tuple[str, Any], ...] = ()  # more arguments for odii.load

    @property
    def is_file(self) -> bool:
        path = Path(self.target)
        return self.weights is None and (path / "odii.json").is_file() or (
            path.suffix.lower() == ".onnx" and path.is_file()
        )


_OPTION = re.compile(r",(names|config|exp|size)=")


def _split_options(text: str) -> tuple[str, tuple[tuple[str, Any], ...]]:
    """``best.pth,names=cat,dog,size=512`` as the model and the options of odii.load."""
    from ..pipeline import parse_names

    if Path(text).exists():
        return text, ()
    model, *parts = _OPTION.split(text)
    options: dict[str, Any] = {}
    for key, value in zip(parts[::2], parts[1::2]):
        opt_key = "class_names" if key == "names" else key
        if not value or opt_key in options:
            raise ValueError(f"{text!r}: {key}= is {'repeated' if value else 'empty'}")
        if key == "names":
            names = parse_names(value)
            options[opt_key] = tuple(names) if isinstance(names, list) else names
        elif key == "size":
            if not (value.isascii() and value.isdigit()) or int(value) <= 0:
                raise ValueError(
                    f"{text!r}: size= must be a positive whole number, got {value!r}"
                )
            options[opt_key] = int(value)
        else:
            options[opt_key] = value
    return model, tuple(options.items())


def parse_model(text: str) -> ModelSpec:
    """A model to compare, with its own options after commas.

    The model is the path of a checkpoint, model folder, ``.onnx`` file or bundle,
    ``NAME=WEIGHTS``, or a name whose weights ODII can download.
    """
    from .. import api, registry
    from ..models.identify import WEIGHT_EXTS, identify, is_model_path

    text, options = _split_options(text)
    path = Path(text)
    spec = ModelSpec(path.name, text, options=options)
    if spec.is_file:
        return spec
    if not registry.has(text) and is_model_path(path):
        given = dict(options)
        name = identify(path, config=given.get("config"), exp=given.get("exp")).loadable_name()
        return ModelSpec(path.name, name, text, options=options)

    name, eq, weights = text.partition("=")
    if eq and (not name or not weights):
        raise ValueError(f"{text!r}: expected NAME=WEIGHTS, such as yolox-s=yolox_s.pth")
    if not eq and path.suffix.lower() in (".onnx", *WEIGHT_EXTS):
        raise FileNotFoundError(f"model file not found: {text}")
    known = {m["name"]: m for m in api.list_models()}
    entry = known[registry.resolve(name).name]  # an unknown name raises KeyError
    if not eq:
        weights = entry.get("hub_id")
        if not weights:
            raise ValueError(
                f"{name} needs a weights file: pass {name}=PATH. "
                f"Get the file from {entry.get('weights_url', 'the project page')}"
            )
    elif not Path(weights).exists() and not entry.get("hub_id"):
        raise FileNotFoundError(f"weights file not found: {weights}")
    return ModelSpec(entry["name"], entry["name"], weights, options=options)


def parse_models(texts: Sequence[str]) -> list[ModelSpec]:
    """Parse several models, and tell apart files of the same name and sizes of the same file."""
    specs = [parse_model(text) for text in texts]
    # a spec named after its file, rather than after a registered model
    paths = [Path(s.weights or s.target).absolute() for s in specs]
    paths = [p if s.label == p.name else None for s, p in zip(specs, paths)]
    out = []
    for spec, path in zip(specs, paths):
        label = spec.label
        if path is not None:
            same = {p for p in paths if p is not None and p.name == path.name}
            depth = 1
            while len({p.parts[-depth:] for p in same}) < len(same):
                depth += 1
            label = "-".join(path.parts[-depth:])
        size = dict(spec.options).get("size")
        twins = [s for s in specs if (s.target, s.weights) == (spec.target, spec.weights)]
        out.append(replace(spec, label=f"{label}-{size}" if size and len(twins) > 1 else label))
    return out


def _key(spec: ModelSpec, settings: dict[str, Any]) -> str:
    """Changes when the model file, dataset or settings change, so old results aren't reused."""
    files = []
    for item in (spec.target, spec.weights, *(v for _, v in spec.options if isinstance(v, str))):
        path = Path(item) if item else None
        if path is not None and path.exists():
            parts = sorted(path.iterdir()) if path.is_dir() else [path]
            files += [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in parts]
    doc = [spec.label, spec.target, spec.weights, spec.exported, files, settings]
    if spec.options:
        doc.append(spec.options)
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:16]


def _runs_on(detector: Any) -> str:
    session = getattr(getattr(detector, "model", None), "session", None)
    if session is not None:
        return session.get_providers()[0].replace("ExecutionProvider", "")
    return str(getattr(detector, "device", "cpu")).split(":")[0].upper()


def _free_memory() -> None:
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is None:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def compare_models(
    models: Sequence[ModelSpec],
    dataset: EvalDataset,
    out_dir: str | Path,
    *,
    load: Callable[[ModelSpec], Any],
    export: bool = False,
    conf: float = 0.001,
    iou: float = 0.65,
    batch_size: int = 8,
    runs: int = 50,
    log: Callable[[str], None] = lambda text: None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Score and time every model, and write ``results.json`` and ``results.md`` to ``out_dir``.

    With ``export``, each PyTorch model is also exported to ``out_dir/bundles`` and compared.
    A model that fails is listed under ``failed``, and the others still run.
    """
    from .bench import collect_env

    labels = [m.label for m in models]
    repeated = sorted({x for x in labels if labels.count(x) > 1})
    if repeated:
        raise ValueError(f"more than one model is called {', '.join(repeated)}")
    out = Path(out_dir)
    (out / "models").mkdir(parents=True, exist_ok=True)
    env = collect_env()
    settings = {
        "dataset": dataset.fingerprint, "conf": conf, "iou": iou, "runs": runs,
        "batch_size": batch_size, "env": env,
    }
    doc: dict[str, Any] = {
        "date": time.strftime("%Y-%m-%d"),
        "env": env,
        "dataset": {
            "source": Path(dataset.source).name,
            "images": len(dataset),
            "objects": dataset.num_annotations,
            "fingerprint": dataset.fingerprint,
        },
        "settings": {"conf": conf, "iou": iou, "runs": runs, "batch_size": batch_size},
        "results": [],
        "failed": [],
    }

    def one(spec: ModelSpec, name: str) -> None:
        saved = out / "models" / f"{name}-{_key(spec, settings)}.json"
        if saved.is_file():
            log(f"{name}: already measured")
            row = json.loads(saved.read_text(encoding="utf-8"))
        else:
            log(f"{name}: measuring")
            row = _measure(load(spec), dataset, conf, iou, batch_size, runs, progress)
            row = {"model": spec.label, "version": "ONNX" if spec.is_file else "PyTorch", **row}
            tmp = saved.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf-8")
            tmp.replace(saved)
        doc["results"].append(row)
        ap = row["metrics"]["AP"]
        log(f"{name}: AP {_points(ap)}, {row['ms']:.1f} ms on {row['runs_on']}")

    def attempt(name: str, step: Callable[[], None]) -> bool:
        ok = False
        try:
            step()
            ok = True
        except Exception as exc:  # noqa: BLE001  # one bad model must not lose the others
            text = str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc)
            log(f"{name}: failed: {text}")
            doc["failed"].append({"model": name, "error": text})
        _free_memory()
        _write(out, doc)
        return ok

    for spec in models:
        ok = attempt(spec.label, lambda spec=spec: one(spec, spec.label))
        if ok and export and not spec.is_file:

            def exported(spec: ModelSpec = spec) -> None:
                bundle = out / "bundles" / f"{spec.label}-{_key(spec, {})}"
                if not (bundle / "odii.json").is_file():
                    log(f"{spec.label}: exporting to ONNX")
                    _export(load(spec), bundle, dataset)
                    _free_memory()
                one(ModelSpec(spec.label, str(bundle), exported=True), f"{spec.label}-onnx")

            attempt(f"{spec.label}-onnx", exported)
    _write(out, doc)
    return doc


def _export(detector: Any, bundle: Path, dataset: EvalDataset) -> None:
    from ..runtime.export import export

    # photos with objects in them, so the check has detections to compare
    images = [str(im.path) for im in dataset.images if len(im.boxes)][:3]
    if not images:
        images = [str(im.path) for im in dataset.images][:3]
    with warnings.catch_warnings():
        torch = sys.modules.get("torch")
        if torch is not None:  # tracing notes; the check against PyTorch covers what they warn of
            warnings.simplefilter("ignore", torch.jit.TracerWarning)
        export(detector, bundle, verify_images=images or None)


def _measure(detector, dataset, conf, iou, batch_size, runs, progress) -> dict[str, Any]:
    from .accuracy import evaluate
    from .bench import bench

    detector.warmup()
    report = evaluate(
        detector, dataset, conf=conf, iou=iou, batch_size=batch_size, progress=progress
    )
    # timed one image at a time at the detector's own threshold, as in normal use
    images = [str(im.path) for im in dataset.images[:_SPEED_IMAGES]]
    speed = bench(detector, images, runs=runs, warmup=10).rows[0]
    summary = report.summary()
    return {
        "runs_on": _runs_on(detector),
        "ms": speed.p50_ms,
        "ms_p95": speed.p95_ms,
        "metrics": summary["metrics"],
        "per_class_ap": {k: v["ap"] for k, v in summary["per_class"].items()},
        "missing_classes": summary["missing_classes"],
    }


def _points(value: float | None) -> str:
    return "n/a" if value is None else f"{100.0 * value:.1f}"


def to_markdown(doc: dict[str, Any]) -> str:
    env, data = doc["env"], doc["dataset"]
    lines = [
        f"# Model comparison on {data['source']}",
        "",
        f"{data['images']} images, {data['objects']} labeled objects. Measured {doc['date']}.",
        "",
        "| Model | Version | Runs on | " + " | ".join(_COLUMNS) + " | ms per image |",
        "| :--- | :--- | :--- |" + " ---: |" * (len(_COLUMNS) + 1),
    ]
    for r in doc["results"]:
        scores = " | ".join(_points(r["metrics"].get(k)) for k in _COLUMNS)
        label = str(r["model"]).replace("|", r"\|")
        lines.append(
            f"| {label} | {r['version']} | {r['runs_on']} | {scores} | {r['ms']:.1f} |"
        )
    s = doc["settings"]
    lines += [
        "",
        (
            f"AP uses conf {s['conf']:g} and NMS IoU {s['iou']:g}. Time is the median of "
            f"{s['runs']} runs, one image at a time, including pre- and postprocessing."
        ),
    ]
    missing = {c for r in doc["results"] for c in r["missing_classes"]}
    if missing:
        lines += ["", f"Counted as zero AP where a model lacks them: {', '.join(sorted(missing))}."]
    if doc["failed"]:
        lines += ["", "Failed:", ""]
        lines += [f"- {f['model']}: {' '.join(f['error'].split())}" for f in doc["failed"]]
    lines += ["", "## Device", "", "| | |", "| :--- | :--- |"]
    lines += [f"| {k} | {v} |" for k, v in env.items()]
    return "\n".join(lines) + "\n"


def _write(out: Path, doc: dict[str, Any]) -> None:
    text = json.dumps(doc, indent=2, allow_nan=False)
    (out / "results.json").write_text(text + "\n", encoding="utf-8")
    (out / "results.md").write_text(to_markdown(doc), encoding="utf-8")


__all__ = ["ModelSpec", "compare_models", "parse_model", "to_markdown"]
