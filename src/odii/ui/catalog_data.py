"""Static VOC2007 benchmark metadata and local weight/file discovery (torch-free).

Benchmark numbers come from ``docs/models.md`` (Pascal VOC 2007 test set,
4,952 images, evaluated with default ``odii eval`` settings on Apple M5,
macOS 26.6, PyTorch 2.14.1 MPS, ONNX Runtime 1.23.2 CoreML, 2026-12-25).
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from ..models.identify import WEIGHT_EXTS, ModelFile, identify, is_model_folder

# model_name -> metadata merged onto odii.list_models() entries.
# Tuple order for voc: (ap, ap50, aps, apm, apl, export_ap); None is not measured
_VOC_SCORES: dict[str, tuple[float, float, float, float, float, float | None]] = {
    "rfdetr-l": (76.8, 93.2, 40.0, 64.5, 84.2, 76.8),
    "rfdetr-m": (76.5, 93.1, 36.7, 62.9, 83.9, 76.5),
    "rfdetr-s": (75.9, 92.8, 39.4, 61.9, 83.4, 75.9),
    "dfine-x": (75.8, 92.6, 36.3, 62.4, 82.6, 75.8),
    "dfine-l": (74.5, 91.8, 38.3, 59.5, 81.4, 74.5),
    "rfdetr-n": (74.2, 91.9, 36.9, 58.8, 82.0, 74.2),
    "yolov9-c": (73.0, 90.4, 39.5, 59.8, 78.8, 73.0),
    "dfine-m": (72.7, 90.4, 34.7, 57.5, 79.6, 72.7),
    "yolov9-m": (72.0, 89.8, 39.3, 58.1, 77.8, 72.0),
    "yolox-x": (71.9, 90.3, 37.5, 58.9, 77.5, 71.9),
    "yolov7": (70.7, 89.9, 40.1, 58.3, 77.2, 70.7),
    "yolox-l": (70.5, 89.3, 31.2, 57.5, 76.1, 70.6),
    "dfine-s": (69.9, 88.3, 33.5, 54.1, 76.9, 69.9),
    "yolov9-s": (69.1, 87.2, 32.8, 53.8, 74.9, 69.1),
    "yolox-m": (67.9, 88.3, 32.8, 55.1, 73.0, 67.9),
    "dfine-n": (66.7, 86.4, 30.5, 48.4, 73.9, 66.7),
    "fasterrcnn-r50v2": (66.5, 89.2, 31.9, 55.0, 72.0, None),
    "yolov9-t": (62.8, 82.3, 32.2, 45.9, 68.5, 62.8),
    "yolov4": (62.6, 87.0, 38.4, 55.0, 67.9, 62.6),
    "yolox-s": (60.7, 84.4, 29.2, 49.6, 65.1, 60.7),
    "fasterrcnn-mobilenet": (56.6, 82.9, 18.3, 41.5, 62.7, None),
    "fasterrcnn-r50": (53.8, 81.3, 25.3, 45.9, 58.4, None),
    "yolov3": (53.1, 82.5, 23.1, 39.2, 58.5, 53.1),
    "fasterrcnn-mobilenet-320": (49.2, 75.7, 4.0, 25.9, 58.4, None),
}

_NO_HALF_MODELS = frozenset({"rfdetr-l", "dfine-n", "dfine-s", "dfine-m", "dfine-l", "dfine-x"})

_SAMPLE_HINTS: dict[str, str] = {
    "crossing_shibuya.jpg": "Dense street scene (1920x1080), great for tiling",
    "crowded_474028.jpg": "Crowded scene (640x427), good for NMS & conf sweeps",
    "portrait_303818.jpg": "Portrait framing (480x640), tests aspect-ratio handling",
    "test_image.jpg": "Standard demo photo (900x613), quick parity check",
    "red_squirrel.jpg": "Domain sample (960x749), pairs with squirrel checkpoint",
    "e18.ogv": "Traffic clip (1280x720, 30 fps), great for ByteTrack",
    "jijiga.ogv": "Moving street video (1920x1080), good for BoT-SORT",
    "tracked.mp4": "Pre-annotated tracking sample video (1280x720)",
}


def model_nms_mode(name: str | None, family: str | None = None) -> str:
    """Return ``'none'``, ``'class-agnostic'``, or ``'per-class'`` for a model."""
    fam = (family or "").lower()
    nm = (name or "").lower()
    if fam in ("rfdetr", "dfine") or nm.startswith(("rfdetr", "dfine")):
        return "none"
    if fam == "yolox" or nm.startswith("yolox"):
        return "class-agnostic"
    return "per-class"


def model_supports_half(name: str | None, *, is_torch: bool = True) -> bool:
    """Whether FP16 ONNX export is supported for ``name``."""
    if not is_torch:
        return False
    if not name:
        return True
    nm = name.lower()
    # registered names and aliases of the families without FP16 export
    no_half = ("dfine-", "fasterrcnn-", "fasterrcnn_", "faster-rcnn-")
    return not (nm in _NO_HALF_MODELS or nm.startswith(no_half))


def sample_hint(name: str) -> str:
    """Return a concise human-readable hint for a known sample filename."""
    return _SAMPLE_HINTS.get(name, "")


# (path, size, modified) -> what the file is, so that opening the catalog again is instant
_IDENTIFIED_MAX = 512
_IDENTIFIED_LOCK = threading.Lock()
_IDENTIFIED: dict[tuple[str, int, int], ModelFile] = {}


def _describe(path: Path) -> dict[str, Any]:
    """Catalog fields read from the file itself, without PyTorch and without running its code."""
    ident = path / "config.json" if path.is_dir() else path
    try:
        stat = ident.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        with _IDENTIFIED_LOCK:
            info = _IDENTIFIED.get(key)
        if info is None:
            info = identify(path)
            with _IDENTIFIED_LOCK:
                _IDENTIFIED[key] = info
                while len(_IDENTIFIED) > _IDENTIFIED_MAX:
                    _IDENTIFIED.pop(next(iter(_IDENTIFIED)))
    except (OSError, ValueError) as exc:
        info = ModelFile(str(path), "checkpoint", problem=str(exc))
    return {
        "suggested_model": info.model,
        "title": info.title,
        "num_classes": info.num_classes,
        "needs": list(info.needs),
        "problem": info.problem,
        "standard": info.is_coco and info.model is not None,
    }


def _hf_cache_exists(repo_id: str | None) -> bool:
    if not repo_id:
        return False
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    repo_dir = cache_dir / f"models--{repo_id.replace('/', '--')}"
    return repo_dir.is_dir()


_UNREAD: dict[str, Any] = {"suggested_model": None, "title": None, "num_classes": None,
                           "needs": [], "problem": None, "standard": False}


def _scan_dir_for_local_files(
    root: Path,
    *,
    max_depth: int = 3,
    seen: set[Path] | None = None,
) -> list[dict[str, Any]]:
    if seen is None:
        seen = set()
    results: list[dict[str, Any]] = []
    root_resolved = root.resolve()
    if not root_resolved.is_dir():
        return results

    def _walk(cur: Path, depth: int) -> None:
        try:
            entries = sorted(cur.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return
        for entry in entries:
            if entry.name.startswith("."):
                continue
            try:
                resolved = entry.resolve()
            except OSError:
                continue
            if resolved in seen:
                continue
            if entry.is_dir():
                if is_model_folder(entry):
                    seen.add(resolved)
                    try:
                        size = sum(f.stat().st_size for f in entry.glob("*.safetensors"))
                    except OSError:
                        size = 0
                    results.append({"path": str(entry), "name": entry.name, "kind": "folder",
                                    "size_bytes": size, **_describe(entry)})
                    continue
                if (entry / "odii.json").is_file():
                    seen.add(resolved)
                    onnx_path = entry / "model.onnx"
                    size = 0
                    if onnx_path.is_file():
                        try:
                            size = onnx_path.stat().st_size
                        except OSError:
                            size = 0
                    results.append(
                        {
                            "path": str(entry),
                            "name": entry.name,
                            "kind": "bundle",
                            "size_bytes": size,
                            **_UNREAD,
                        }
                    )
                    continue
                if depth < max_depth:
                    _walk(entry, depth + 1)
                continue
            if not entry.is_file():
                continue
            ext = entry.suffix.lower()
            if ext == ".onnx":
                kind = "onnx"
            elif ext in WEIGHT_EXTS:
                kind = "weights"
            else:
                continue
            seen.add(resolved)
            try:
                size = entry.stat().st_size
            except OSError:
                size = 0
            results.append(
                {
                    "path": str(entry),
                    "name": entry.name,
                    "kind": kind,
                    "size_bytes": size,
                    # opening an .onnx file takes a while, so it is read when it is picked
                    **(_describe(entry) if kind == "weights" else _UNREAD),
                }
            )

    _walk(root_resolved, 0)
    return results


def discover_local_files(weight_dirs: list[Path]) -> list[dict[str, Any]]:
    """Scan ``weight_dirs`` for ``.onnx`` files, bundles, checkpoints and model folders."""
    seen: set[Path] = set()
    files: list[dict[str, Any]] = []
    for directory in weight_dirs:
        if directory.is_dir():
            files.extend(_scan_dir_for_local_files(directory, max_depth=3, seen=seen))
    files.sort(key=lambda item: (item["kind"], item["name"].lower(), item["path"].lower()))
    return files


def build_catalog(raw_models: list[dict[str, Any]], weight_dirs: list[Path]) -> dict[str, Any]:
    """Merge ``odii.list_models()`` with VOC2007 scores and local readiness flags."""
    local_files = discover_local_files(weight_dirs)
    local_by_model: dict[str, list[str]] = {}
    for entry in local_files:
        suggested = entry.get("suggested_model")
        # a model trained on other classes must not stand in for the built-in one
        if suggested and entry["standard"] and entry["kind"] in ("weights", "folder"):
            local_by_model.setdefault(suggested, []).append(entry["path"])

    models: list[dict[str, Any]] = []
    for m in raw_models:
        name = m["name"]
        family = m.get("family", "")
        hub_id = m.get("hub_id")
        auto_download = family in ("rfdetr", "dfine") and bool(hub_id)
        voc = _VOC_SCORES.get(name)
        matching_paths = list(local_by_model.get(name, []))
        local_ready = bool(matching_paths) or _hf_cache_exists(hub_id)

        merged = dict(m)
        merged.update(
            {
                "voc_ap": voc[0] if voc else None,
                "voc_ap50": voc[1] if voc else None,
                "voc_aps": voc[2] if voc else None,
                "voc_apm": voc[3] if voc else None,
                "voc_apl": voc[4] if voc else None,
                "voc_export_ap": voc[5] if voc else None,
                "nms": model_nms_mode(name, family),
                "default_weights": hub_id if auto_download else None,
                "auto_download": auto_download,
                "supports_half": model_supports_half(name, is_torch=True),
                "local_ready": local_ready,
                "local_paths": matching_paths,
            }
        )
        models.append(merged)

    return {"models": models, "local_files": local_files}
