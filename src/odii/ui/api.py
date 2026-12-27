"""HTTP API endpoint handlers for ODII Studio (torch-free at import time)."""

from __future__ import annotations

import base64
import copy
import importlib.util
import json
import logging
import math
import queue
import quopri
import tempfile
import threading
import time
import uuid
from collections import Counter
from contextlib import ExitStack, nullcontext
from email import policy as email_policy
from email.message import Message
from email.parser import BytesParser
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..detections import Detections
from ..enhancers.tiled import _compute_tile_grid
from ..models.identify import identify
from ..pipeline import Pipeline, _display_image, _load_for, _resolve_names, parse_names
from ..post.filters import SizeFilter, ZoneFilter
from ..pre.hooks import ComposePre, ROICrop
from ..pre.quality import InputQualityGate
from ..registry import default_weights, has, resolve
from ..runtime.serve import _concurrency_safe, _decode_image
from .catalog_data import build_catalog
from .state import APIError, LoadedModelEntry, StudioState, TrackJob

_LOG = logging.getLogger(__name__)
_MAX_PREVIEW_WIDTH = 960
_PREVIEW_JPEG_QUALITY = 78
_TRACK_QUEUE_MAX = 16
_TRACK_PUSH_TIMEOUT_S = 30.0
_TRACK_FOURCC = "mp4v"
_MAX_CLASS_ID = 10_000
_SENSITIVE_DIR_NAMES = frozenset({".ssh", ".gnupg", ".aws", ".git"})
_SENSITIVE_PREFIXES = (
    Path("/etc"),
    Path("/usr"),
    Path("/System"),
    Path("/bin"),
    Path("/sbin"),
    Path("/var"),
)


def _run_locked(entry: LoadedModelEntry, fn, *others: LoadedModelEntry):
    """Call ``fn`` holding the lock of every model it runs.

    Locks are taken in model id order, so that two requests that share models
    can't each hold one and wait for the other.
    """
    entries = {e.id: e for e in (entry, *others)}
    with ExitStack() as locks:
        for model_id in sorted(entries):
            if not _concurrency_safe(entries[model_id].detector):
                locks.enter_context(entries[model_id].lock)
        return fn()


def _parse_multipart_file(content_type: str, body: bytes) -> tuple[str, bytes] | None:
    """Extract ``(filename, bytes)`` for the first uploaded file without copying ``body``."""
    ct_msg = Message()
    ct_msg["Content-Type"] = content_type
    boundary = ct_msg.get_param("boundary")
    if not boundary or not isinstance(boundary, str):
        return None
    try:
        delim = b"--" + boundary.encode("latin-1")
    except UnicodeEncodeError as exc:
        raise APIError(400, "Invalid multipart boundary", code="BAD_REQUEST") from exc

    pos = body.find(delim)
    fallback: tuple[str, bytes] | None = None
    while pos != -1:
        after_delim = pos + len(delim)
        if body[after_delim : after_delim + 2] == b"--":
            break
        if body[after_delim : after_delim + 2] == b"\r\n":
            hdr_start = after_delim + 2
        elif body[after_delim : after_delim + 1] == b"\n":
            hdr_start = after_delim + 1
        else:
            pos = body.find(delim, after_delim)
            continue

        hdr_end = body.find(b"\r\n\r\n", hdr_start)
        sep_len = 4
        if hdr_end == -1:
            hdr_end = body.find(b"\n\n", hdr_start)
            sep_len = 2
        if hdr_end == -1:
            break

        payload_start = hdr_end + sep_len
        next_pos = body.find(b"\r\n" + delim, payload_start)
        if next_pos != -1:
            payload_end = next_pos
            pos = next_pos + 2
        else:
            next_pos = body.find(b"\n" + delim, payload_start)
            if next_pos == -1:
                break
            payload_end = next_pos
            pos = next_pos + 1

        part_headers = BytesParser(policy=email_policy.default).parsebytes(
            body[hdr_start:hdr_end] + b"\r\n\r\n"
        )
        raw_payload = body[payload_start:payload_end]
        cte = (part_headers.get("Content-Transfer-Encoding") or "").strip().lower()
        if cte == "base64":
            payload = base64.b64decode(raw_payload)
        elif cte == "quoted-printable":
            payload = quopri.decodestring(raw_payload)
        else:
            payload = raw_payload

        if not payload:
            continue
        filename = part_headers.get_filename()
        if filename:
            return (Path(filename).name, payload)
        if fallback is None:
            fallback = ("upload.bin", payload)
    return fallback


def _is_trust_error(exc: BaseException) -> bool:
    msg = str(exc)
    return "trust=True" in msg or "pickled Python objects" in msg


def _is_missing_extra_error(exc: ImportError) -> bool:
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in ("torch", "torchvision", "transformers", "onnx", "hotcoco", "pip install")
    )


def _as_optional_float(value: Any, name: str) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise APIError(400, f"Invalid {name}: {value!r}", code="BAD_REQUEST")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise APIError(400, f"Invalid {name}: {value!r}", code="BAD_REQUEST") from exc
    if not math.isfinite(out):
        raise APIError(400, f"{name} must be finite, got {value!r}", code="BAD_REQUEST")
    return out


def _as_unit_float(value: Any, name: str) -> float | None:
    out = _as_optional_float(value, name)
    if out is not None and not 0.0 <= out <= 1.0:
        raise APIError(400, f"{name} must be in [0, 1]", code="BAD_REQUEST")
    return out


def _as_optional_int(value: Any, name: str) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise APIError(400, f"Invalid {name}: {value!r}", code="BAD_REQUEST")
    if isinstance(value, float) and not math.isfinite(value):
        raise APIError(400, f"{name} must be finite, got {value!r}", code="BAD_REQUEST")
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise APIError(400, f"Invalid {name}: {value!r}", code="BAD_REQUEST") from exc


def _apply_frame_options(
    det: Any,
    pre: dict[str, Any],
    post: dict[str, Any],
    classes: list[str] | None,
) -> tuple[Any, tuple[int, int, int, int] | None]:
    """Return ``(detector, roi_xyxy)`` with the ROI, filters and classes on a shallow copy.

    Only a ``Pipeline`` takes these options. Anything else is returned unchanged.
    """
    roi_xyxy: tuple[int, int, int, int] | None = None
    need_pipe_copy = False
    new_pre_hooks = None
    new_post_filters = None

    if isinstance(det, Pipeline):
        hooks = list(det.pre_hooks.hooks)
        roi_raw = pre.get("roi")
        if roi_raw is not None:
            if not isinstance(roi_raw, (list, tuple)) or len(roi_raw) != 4:
                raise APIError(400, "pre.roi must be [x1, y1, x2, y2]", code="BAD_REQUEST")
            coords: list[int] = []
            for v in roi_raw:
                fv = _as_optional_float(v, "pre.roi")
                if fv is None:
                    raise APIError(400, "pre.roi must contain numeric values", code="BAD_REQUEST")
                coords.append(round(fv))
            x1, y1, x2, y2 = coords
            if x2 <= x1 or y2 <= y1:
                raise APIError(
                    400,
                    f"pre.roi must have x2 > x1 and y2 > y1, got {roi_raw!r}",
                    code="BAD_REQUEST",
                )
            roi_xyxy = (x1, y1, x2, y2)
            # Replace any existing ROICrop on the shallow copy with the requested one.
            hooks = [ROICrop(roi_xyxy), *[h for h in hooks if not isinstance(h, ROICrop)]]
            new_pre_hooks = ComposePre(hooks)
            need_pipe_copy = True

        filters = list(det.post_filters)
        zone_cfg = post.get("zone")
        if isinstance(zone_cfg, dict) and zone_cfg.get("polygons"):
            polygons = zone_cfg["polygons"]
            mode = str(zone_cfg.get("mode", "center"))
            try:
                filters.append(ZoneFilter(polygons, mode=mode))
            except (TypeError, ValueError) as exc:
                raise APIError(400, str(exc), code="BAD_REQUEST") from exc
            new_post_filters = tuple(filters)
            need_pipe_copy = True

        size_cfg = post.get("size")
        if isinstance(size_cfg, dict):
            min_area = _as_optional_float(size_cfg.get("min_area"), "post.size.min_area")
            max_area = _as_optional_float(size_cfg.get("max_area"), "post.size.max_area")
            if min_area is not None or max_area is not None:
                try:
                    filters.append(SizeFilter(min_area=min_area, max_area=max_area))
                except (TypeError, ValueError) as exc:
                    raise APIError(400, str(exc), code="BAD_REQUEST") from exc
                new_post_filters = tuple(filters)
                need_pipe_copy = True

        if classes is not None:
            need_pipe_copy = True

        if need_pipe_copy:
            det = copy.copy(det)
            if new_pre_hooks is not None:
                det._pre_hooks = new_pre_hooks
            if new_post_filters is not None:
                det.post_filters = new_post_filters
            if classes is not None:
                det.classes = list(classes)

    return det, roi_xyxy


def _wants_frame_options(
    pre: dict[str, Any], post: dict[str, Any], classes: list[str] | None
) -> bool:
    zone = post.get("zone")
    size = post.get("size")
    return (
        pre.get("roi") is not None
        or classes is not None
        or (isinstance(zone, dict) and bool(zone.get("polygons")))
        or (
            isinstance(size, dict)
            and any(size.get(k) not in (None, "") for k in ("min_area", "max_area"))
        )
    )


def _build_wrapped_detector(
    base_detector: Any,
    *,
    members: tuple[Any, ...] = (),
    weights: list[float] | None = None,
    enhancers: dict[str, Any] | None = None,
    pre: dict[str, Any] | None = None,
    post: dict[str, Any] | None = None,
    classes: list[str] | None = None,
) -> tuple[Any, tuple[int, int, int, int] | None, dict[str, Any] | None]:
    """Return ``(wrapped_detector, roi_xyxy, tiled_cfg)`` without mutating any detector.

    ``members`` are the detectors to ensemble with ``base_detector``, which stays first.
    ``weights`` has one number for each of them, in the same order.
    """
    tiled_cfg: dict[str, Any] | None = None

    pre = pre or {}
    post = post or {}
    enhancers = enhancers or {}

    if not members:
        det, roi_xyxy = _apply_frame_options(base_detector, pre, post, classes)
    else:
        detectors = (base_detector, *members)
        if _wants_frame_options(pre, post, classes) and not all(
            isinstance(d, Pipeline) for d in detectors
        ):
            raise APIError(
                400,
                "ROI, zone, size and class filters need every combined model to be an "
                "ODII pipeline",
                code="BAD_REQUEST",
            )
        if classes is not None:
            known = {n for d in detectors for n in getattr(d, "class_names", ())}
            unknown = [c for c in classes if c not in known]
            if unknown:
                raise APIError(
                    400, f"No combined model has these classes: {unknown}", code="BAD_REQUEST"
                )
        applied = []
        for d in detectors:
            # A member keeps only the classes it knows. With none of them it returns no
            # boxes, and the ensemble doesn't count it against classes it doesn't have.
            own = None
            if classes is not None:
                own = [c for c in classes if c in getattr(d, "class_names", ())]
            applied.append(_apply_frame_options(d, pre, post, own))
        roi_xyxy = applied[0][1]

        from ..enhancers.ensemble import ensemble

        ens_raw = enhancers.get("ensemble") or {}
        merge = str(ens_raw.get("merge", "wbf"))
        merge_iou = _as_unit_float(ens_raw.get("merge_iou"), "ensemble.merge_iou")
        try:
            det = ensemble(
                [d for d, _ in applied], weights=weights, merge=merge, merge_iou=merge_iou
            )
        except (TypeError, ValueError) as exc:
            raise APIError(400, str(exc), code="BAD_REQUEST") from exc

    tiled_raw = enhancers.get("tiled")
    if isinstance(tiled_raw, dict) and tiled_raw.get("enabled"):
        from ..enhancers.tiled import tiled

        tile_size = _as_optional_int(tiled_raw.get("tile_size"), "tiled.tile_size") or 640
        overlap = _as_optional_float(tiled_raw.get("overlap"), "tiled.overlap")
        overlap = 0.2 if overlap is None else overlap
        full_image = bool(tiled_raw.get("full_image", True))
        drop_cut_boxes = bool(tiled_raw.get("drop_cut_boxes", True))
        merge = str(tiled_raw.get("merge", "wbf"))
        merge_iou = _as_unit_float(tiled_raw.get("merge_iou"), "tiled.merge_iou")
        try:
            det = tiled(
                det,
                tile_size=tile_size,
                overlap=overlap,
                full_image=full_image,
                drop_cut_boxes=drop_cut_boxes,
                merge=merge,
                merge_iou=merge_iou,
            )
        except (TypeError, ValueError) as exc:
            raise APIError(400, str(exc), code="BAD_REQUEST") from exc
        tiled_cfg = {"tile_size": tile_size, "overlap": overlap}

    tta_raw = enhancers.get("tta")
    if isinstance(tta_raw, dict) and tta_raw.get("enabled"):
        from ..enhancers.tta import tta

        flips_raw = tta_raw.get("flips", ["h"])
        if not isinstance(flips_raw, (list, tuple)):
            raise APIError(400, "tta.flips must be a list", code="BAD_REQUEST")
        flips = tuple(flips_raw)
        scales_raw = tta_raw.get("scales", [1.0])
        if not isinstance(scales_raw, (list, tuple)):
            raise APIError(400, "tta.scales must be a list", code="BAD_REQUEST")
        parsed_scales: list[float] = []
        for s in scales_raw:
            fs = _as_optional_float(s, "tta.scales")
            if fs is None or fs <= 0:
                raise APIError(400, f"Invalid tta.scales value: {s!r}", code="BAD_REQUEST")
            parsed_scales.append(fs)
        scales = tuple(parsed_scales)
        merge = str(tta_raw.get("merge", "wbf"))
        merge_iou = _as_unit_float(tta_raw.get("merge_iou"), "tta.merge_iou")
        try:
            det = tta(det, flips=flips, scales=scales, merge=merge, merge_iou=merge_iou)
        except (TypeError, ValueError) as exc:
            raise APIError(400, str(exc), code="BAD_REQUEST") from exc

    return det, roi_xyxy, tiled_cfg


def _ensemble_members(
    state: StudioState, entry: LoadedModelEntry, enhancers: dict[str, Any]
) -> list[LoadedModelEntry]:
    """The loaded models to combine with ``entry``, or ``[]`` when not ensembling.

    Repeated ids and the id of ``entry`` itself are ignored.
    """
    raw = enhancers.get("ensemble")
    if not isinstance(raw, dict) or not raw.get("enabled"):
        return []
    ids = raw.get("model_ids")
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise APIError(400, "ensemble.model_ids must be a list of model ids", code="BAD_REQUEST")
    members: list[LoadedModelEntry] = []
    for model_id in dict.fromkeys(ids):
        if model_id == entry.id:
            continue
        try:
            members.append(state.get_model(model_id))
        except APIError as exc:
            raise APIError(400, str(exc), code="BAD_REQUEST") from exc
    if not members:
        raise APIError(
            400, "ensemble.model_ids needs at least one other loaded model", code="BAD_REQUEST"
        )
    return members


def _ensemble_weights(
    enhancers: dict[str, Any], combined: list[LoadedModelEntry]
) -> list[float] | None:
    """``ensemble.weights`` (model id to number) as a list in the order of ``combined``.

    A model that isn't listed gets 1. ``odii.ensemble`` checks the range of the numbers.
    """
    raw = (enhancers.get("ensemble") or {}).get("weights")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise APIError(
            400, "ensemble.weights must map model ids to numbers", code="BAD_REQUEST"
        )
    unknown = sorted(set(raw) - {e.id for e in combined})
    if unknown:
        raise APIError(
            400,
            f"ensemble.weights has ids that aren't being combined: {unknown}",
            code="BAD_REQUEST",
        )
    weights = []
    for e in combined:
        value = _as_optional_float(raw.get(e.id, 1.0), "ensemble.weights")
        if value is None:
            raise APIError(400, "ensemble.weights values must be numbers", code="BAD_REQUEST")
        weights.append(value)
    return weights


def _reject_ensemble(enhancers: Any) -> None:
    """Refuse an ensemble block where only the Inspect prediction supports one."""
    if isinstance(enhancers, dict) and enhancers.get("ensemble") is not None:
        raise APIError(
            400, "Combining models is only supported in Inspect", code="BAD_REQUEST"
        )


def _tile_grid_coords(
    img: np.ndarray,
    tiled_cfg: dict[str, Any] | None,
    roi_xyxy: tuple[int, int, int, int] | None,
) -> list[list[int]] | None:
    if tiled_cfg is None:
        return None
    tile_size = int(tiled_cfg["tile_size"])
    overlap = float(tiled_cfg["overlap"])
    ox, oy = 0, 0
    view = img
    if roi_xyxy is not None:
        h, w = img.shape[:2]
        x0 = max(0, min(w, roi_xyxy[0]))
        y0 = max(0, min(h, roi_xyxy[1]))
        x1 = max(0, min(w, roi_xyxy[2]))
        y1 = max(0, min(h, roi_xyxy[3]))
        if x1 > x0 and y1 > y0:
            view = img[y0:y1, x0:x1]
            ox, oy = x0, y0
    tiles, origins = _compute_tile_grid(view, tile_size, tile_size, overlap)
    grid: list[list[int]] = []
    for tile, (tx, ty) in zip(tiles, origins):
        th, tw = tile.shape[:2]
        grid.append([ox + tx, oy + ty, ox + tx + tw, oy + ty + th])
    return grid


def _compute_quality(img: np.ndarray, pre: dict[str, Any] | None) -> dict[str, Any] | None:
    qg_cfg = (pre or {}).get("quality_gate")
    min_blur = None
    if isinstance(qg_cfg, dict) and qg_cfg.get("enabled"):
        min_blur = _as_optional_float(qg_cfg.get("min_blur"), "pre.quality_gate.min_blur")
        if min_blur is None:
            min_blur = 20.0
    try:
        return InputQualityGate(min_blur=min_blur)(img).to_dict()
    except (TypeError, ValueError, cv2.error):
        return None


def _encode_preview_jpeg(image: np.ndarray) -> str:
    h, w = image.shape[:2]
    preview = image
    if w > _MAX_PREVIEW_WIDTH:
        scale = _MAX_PREVIEW_WIDTH / float(w)
        new_h = max(1, round(h * scale))
        preview = cv2.resize(image, (_MAX_PREVIEW_WIDTH, new_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), _PREVIEW_JPEG_QUALITY])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _build_detections_from_payload(payload: dict[str, Any]) -> Detections:
    boxes_raw = payload.get("boxes", [])
    scores_raw = payload.get("scores", [])
    class_ids_raw = payload.get("class_ids", [])
    names_raw = payload.get("class_names", [])

    try:
        boxes = (
            np.asarray(boxes_raw, dtype=np.float32).reshape(-1, 4)
            if len(boxes_raw)
            else np.zeros((0, 4), dtype=np.float32)
        )
        scores = np.asarray(scores_raw, dtype=np.float32).reshape(-1)
        class_ids = np.asarray(class_ids_raw, dtype=np.int64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise APIError(400, f"Invalid detection arrays: {exc}", code="BAD_REQUEST") from exc

    if len(boxes) != len(scores) or len(boxes) != len(class_ids):
        raise APIError(
            400,
            "boxes, scores, and class_ids must have the same length",
            code="BAD_REQUEST",
        )

    # Support either per-box labels (Detections.to_dict format) or full class list.
    resolved_names: list[str] = []
    if len(class_ids) > 0:
        min_cid = int(class_ids.min())
        max_cid = int(class_ids.max())
        if min_cid < 0 or max_cid > _MAX_CLASS_ID:
            raise APIError(
                400,
                f"class_ids must be in [0, {_MAX_CLASS_ID}], got range [{min_cid}, {max_cid}]",
                code="BAD_REQUEST",
            )
        if len(names_raw) == len(class_ids):
            resolved_names = [f"class_{i}" for i in range(max_cid + 1)]
            for cid, lbl in zip(class_ids.tolist(), names_raw):
                if 0 <= cid < len(resolved_names) and lbl:
                    resolved_names[cid] = str(lbl)
        elif len(names_raw) > max_cid:
            resolved_names = [str(n) for n in names_raw]
        else:
            resolved_names = [str(n) for n in names_raw]
    else:
        resolved_names = [str(n) for n in names_raw]

    return Detections(boxes, scores, class_ids, resolved_names)


def _is_under(path: Path, prefix: Path) -> bool:
    try:
        path.relative_to(prefix)
        return True
    except ValueError:
        return False


def _validate_export_dir(out_dir: str) -> Path:
    if not isinstance(out_dir, str) or not out_dir.strip() or "\x00" in out_dir:
        raise APIError(400, "out_dir must be a non-empty directory path", code="BAD_REQUEST")
    target = Path(out_dir).expanduser().resolve()
    if target == Path("/") or target == Path.home().resolve():
        raise APIError(
            400,
            f"Refusing to export directly into protected directory {target}",
            code="BAD_REQUEST",
        )
    if any(part in _SENSITIVE_DIR_NAMES for part in target.parts):
        raise APIError(
            400,
            f"Refusing to export into sensitive directory {target}",
            code="BAD_REQUEST",
        )
    allowed_temp_roots = (
        Path(tempfile.gettempdir()).resolve(),
        Path("/var/folders").resolve(),
        Path("/var/tmp").resolve(),
    )
    in_temp = any(_is_under(target, root) for root in allowed_temp_roots)
    if not in_temp:
        for prefix in _SENSITIVE_PREFIXES:
            resolved_prefix = prefix.resolve()
            if _is_under(target, prefix) or _is_under(target, resolved_prefix):
                raise APIError(
                    400,
                    f"Refusing to export into system directory {target}",
                    code="BAD_REQUEST",
                )
    if target.exists() and not target.is_dir():
        raise APIError(400, f"Export target is not a directory: {target}", code="BAD_REQUEST")
    return target


# -- endpoint handlers --------------------------------------------------------


def handle_health(state: StudioState) -> dict[str, Any]:
    from importlib.metadata import PackageNotFoundError, version

    try:
        pkg_version = version("pyodii")
    except PackageNotFoundError:
        pkg_version = "0.2.0.dev0"
    return {
        "status": "ok",
        "version": pkg_version,
        "capabilities": state.capabilities(),
        "loaded_models": state.model_count(),
    }


def handle_catalog(state: StudioState) -> dict[str, Any]:
    from .. import api as odii_api

    return build_catalog(odii_api.list_models(), state.weight_dirs())


def handle_list_models(state: StudioState) -> dict[str, Any]:
    return {"models": state.list_models()}


def _typed_path(value: Any) -> str | None:
    """A path as people paste it: maybe quoted, with ``~`` or spaces around it."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise APIError(400, "Paths must be text", code="BAD_REQUEST")
    text = value.strip()
    if len(text) > 1 and text[0] == text[-1] and text[0] in "'\"":
        text = text[1:-1]
    return str(Path(text).expanduser()) if text.startswith("~") else text or None


def _typed_names(value: Any) -> str | list[str] | None:
    if isinstance(value, list):
        return [str(n) for n in value] or None
    return parse_names(_typed_path(value))


def handle_inspect_model(state: StudioState, payload: dict[str, Any]) -> dict[str, Any]:
    """Say what a model name or file is, and what else is needed to load it."""

    target = _typed_path(payload.get("model"))
    if target is None:
        raise APIError(400, "'model' is required", code="BAD_REQUEST")
    if has(target):
        entry = resolve(target)
        info: dict[str, Any] = {
            "kind": "name", "model": entry.name, "needs": [], "problem": None, "title": None,
            "num_classes": None, "class_names": None, "input_size": entry.metadata.get("input_size"),
            "auto_download": default_weights(target) is not None,
        }
    else:
        try:
            info = identify(
                target,
                config=_typed_path(payload.get("config")),
                exp=_typed_path(payload.get("exp")),
            ).to_dict()
        except FileNotFoundError as exc:
            raise APIError(404, str(exc), code="NOT_FOUND") from exc
        except ImportError as exc:
            raise APIError(400, str(exc), code="MISSING_EXTRA") from exc
        except OSError as exc:
            raise APIError(400, f"Can't read {target}: {exc.strerror}", code="BAD_REQUEST") from exc
    info["name"] = Path(target).name

    # the user's own class names, read back so that the page can show and count them
    names, info["given_names"], info["names_problem"] = _typed_names(payload.get("names")), None, None
    if names is not None:
        try:
            info["given_names"] = given = _resolve_names(names)
            count = info.get("num_classes")
            if count and len(given) != count:
                info["names_problem"] = (
                    f"The model has {count} {'class' if count == 1 else 'classes'}, but this "
                    f"gives {len(given)} {'name' if len(given) == 1 else 'names'}.")
        except (OSError, ValueError) as exc:
            info["names_problem"] = str(exc)
    return {"info": info}


def handle_load_model(state: StudioState, payload: dict[str, Any]) -> dict[str, Any]:
    import odii

    model_target = payload.get("model")
    if not isinstance(model_target, str) or not model_target.strip():
        raise APIError(400, "'model' is required", code="BAD_REQUEST")

    model_target = _typed_path(model_target)
    weights = _typed_path(payload.get("weights"))
    if weights is None:
        weights = default_weights(model_target)
    names = _typed_names(payload.get("names"))
    device = payload.get("device") or "auto"
    kw: dict[str, Any] = {
        "config": _typed_path(payload.get("config")),
        "exp": _typed_path(payload.get("exp")),
        "size": _as_optional_int(payload.get("size") or None, "size"),
        "trust": bool(payload.get("trust", False)),
    }
    kw = {k: v for k, v in kw.items() if v}

    try:
        detector = odii.load(
            model_target,
            weights=weights,
            device=device,
            class_names=names,
            **kw,
        )
    except ValueError as exc:
        if _is_trust_error(exc):
            raise APIError(400, str(exc), code="TRUST_REQUIRED") from exc
        raise APIError(400, str(exc), code="BAD_REQUEST") from exc
    except ImportError as exc:
        code = "MISSING_EXTRA" if _is_missing_extra_error(exc) else "INTERNAL"
        raise APIError(400, str(exc), code=code) from exc
    except FileNotFoundError as exc:
        raise APIError(404, str(exc), code="NOT_FOUND") from exc
    except KeyError as exc:
        msg = exc.args[0] if exc.args else str(exc)
        raise APIError(400, str(msg), code="BAD_REQUEST") from exc
    except Exception as exc:  # a damaged file or a faulty experiment file can raise anything
        _LOG.exception("Could not load %s", model_target)
        raise APIError(400, f"Couldn't load {Path(model_target).name}: {exc}",
                       code="BAD_REQUEST") from exc

    entry = state.register_model(
        detector,
        target=model_target,
        weights=weights,
        device=device,
        options={**kw, "names": names},
    )
    return {"model": entry.to_dict()}


def handle_delete_model(state: StudioState, model_id: str) -> dict[str, Any]:
    state.delete_model(model_id)
    return {"deleted": True, "id": model_id}


def handle_list_samples(state: StudioState) -> dict[str, Any]:
    return {"samples": state.list_samples()}


def handle_upload_media(
    state: StudioState, content_type: str, body: bytes
) -> dict[str, Any]:
    if not body:
        raise APIError(400, "Empty upload body", code="BAD_REQUEST")
    if not content_type.lower().startswith("multipart/form-data"):
        raise APIError(
            400,
            "Expected multipart/form-data upload",
            code="BAD_REQUEST",
        )
    parsed = _parse_multipart_file(content_type, body)
    if parsed is None:
        raise APIError(400, "No file found in multipart upload", code="BAD_REQUEST")
    filename, data = parsed
    rec = state.register_upload(filename, data)
    return rec.to_dict()


def handle_predict(state: StudioState, payload: dict[str, Any]) -> dict[str, Any]:
    model_id = payload.get("model_id")
    source_kind = payload.get("source_kind")
    source_id = payload.get("source_id")
    if not model_id or not source_kind or not source_id:
        raise APIError(
            400,
            "model_id, source_kind, and source_id are required",
            code="BAD_REQUEST",
        )

    entry = state.get_model(str(model_id))
    media = state.resolve_media(str(source_kind), str(source_id))
    if media.kind != "image":
        raise APIError(400, f"{media.name!r} is not an image", code="BAD_REQUEST")

    conf_floor = _as_unit_float(payload.get("conf_floor"), "conf_floor")
    if conf_floor is None:
        conf_floor = 0.05

    iou = _as_unit_float(payload.get("iou"), "iou")

    enhancers = payload.get("enhancers") or {}
    pre = payload.get("pre") or {}
    post = payload.get("post") or {}

    members = _ensemble_members(state, entry, enhancers)
    weights = _ensemble_weights(enhancers, [entry, *members]) if members else None
    det, roi_xyxy, tiled_cfg = _build_wrapped_detector(
        entry.detector,
        members=tuple(m.detector for m in members),
        weights=weights,
        enhancers=enhancers,
        pre=pre,
        post=post,
    )

    try:
        img = _load_for(det if members else entry.detector, media.path)
    except (ValueError, FileNotFoundError) as exc:
        raise APIError(400, str(exc), code="BAD_REQUEST") from exc

    h, w = img.shape[:2]
    quality = _compute_quality(img, pre)
    tile_grid = _tile_grid_coords(img, tiled_cfg, roi_xyxy)

    call_kwargs: dict[str, Any] = {"conf": conf_floor}
    if iou is not None:
        call_kwargs["iou"] = iou

    t0 = time.perf_counter()
    try:
        dets: Detections = _run_locked(entry, lambda: det(img, **call_kwargs), *members)
    except ValueError as exc:
        raise APIError(400, str(exc), code="BAD_REQUEST") from exc
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "model_id": entry.id,
        "width": int(w),
        "height": int(h),
        "latency_ms": float(latency_ms),
        "conf_floor": float(conf_floor),
        "boxes": dets.xyxy.tolist(),
        "scores": dets.scores.tolist(),
        "class_ids": dets.class_ids.tolist(),
        "class_names": dets.labels(),
        "disagreement": dets.disagreement.tolist() if dets.disagreement is not None else None,
        "quality": quality,
        "tile_grid": tile_grid,
    }


def handle_export_annotations(
    state: StudioState, payload: dict[str, Any]
) -> tuple[str, str, bytes]:
    """Return ``(content_type, filename, body_bytes)`` for exported annotations."""
    source_kind = payload.get("source_kind")
    source_id = payload.get("source_id")
    fmt = str(payload.get("format", "")).lower().strip()
    if not source_kind or not source_id:
        raise APIError(400, "source_kind and source_id are required", code="BAD_REQUEST")
    media = state.resolve_media(str(source_kind), str(source_id))
    stem = Path(media.name).stem
    dets = _build_detections_from_payload(payload)

    h, w = media.height, media.width
    if (h <= 0 or w <= 0) and media.kind == "image":
        img = cv2.imread(str(media.path))
        if img is not None:
            h, w = img.shape[:2]

    if fmt == "yolo":
        if h <= 0 or w <= 0:
            raise APIError(400, "Image dimensions unavailable for YOLO export", code="BAD_REQUEST")
        lines = dets.to_yolo((h, w), include_conf=True)
        text = ("\n".join(lines) + "\n") if lines else ""
        return "text/plain; charset=utf-8", f"{stem}.txt", text.encode("utf-8")

    if fmt == "coco":
        anns = dets.to_coco(image_id=1, start_ann_id=1)
        cat_map: dict[int, str] = {}
        for cid, label in zip(dets.class_ids.tolist(), dets.labels()):
            cat_map.setdefault(int(cid), label)
        categories = [
            {"id": cid, "name": name} for cid, name in sorted(cat_map.items())
        ]
        doc = {
            "images": [{"id": 1, "file_name": media.name, "width": w, "height": h}],
            "annotations": anns,
            "categories": categories,
        }
        return "application/json", f"{stem}.coco.json", json.dumps(doc, indent=2).encode("utf-8")

    if fmt == "csv":
        return "text/csv; charset=utf-8", f"{stem}.csv", dets.to_csv().encode("utf-8")

    if fmt == "json":
        return (
            "application/json",
            f"{stem}.json",
            json.dumps(dets.to_dict(), indent=2).encode("utf-8"),
        )

    if fmt == "annotated_png":
        if media.kind != "image":
            raise APIError(400, "annotated_png requires an image source", code="BAD_REQUEST")
        img = cv2.imread(str(media.path), cv2.IMREAD_COLOR)
        if img is None:
            raise APIError(400, f"Could not read image {media.name!r}", code="BAD_REQUEST")
        annotated = dets.plot(img)
        ok, buf = cv2.imencode(".png", annotated)
        if not ok:
            raise APIError(500, "Failed to encode PNG", code="INTERNAL")
        return "image/png", f"{stem}_annotated.png", buf.tobytes()

    raise APIError(
        400,
        f"Unsupported export format {fmt!r}; expected yolo, coco, csv, json, or annotated_png",
        code="BAD_REQUEST",
    )


def handle_diff(state: StudioState, payload: dict[str, Any]) -> dict[str, Any]:
    from .._kernels import box_match
    from ..eval.diff import shared_class_ids

    source_kind = payload.get("source_kind")
    source_id = payload.get("source_id")
    baseline_cfg = payload.get("baseline")
    candidate_cfg = payload.get("candidate")
    if not source_kind or not source_id or not isinstance(baseline_cfg, dict) or not isinstance(
        candidate_cfg, dict
    ):
        raise APIError(
            400,
            "source_kind, source_id, baseline, and candidate are required",
            code="BAD_REQUEST",
        )

    for cfg in (payload, baseline_cfg, candidate_cfg):
        _reject_ensemble(cfg.get("enhancers"))

    iou_match = _as_unit_float(payload.get("iou_match"), "iou_match")
    iou_match = 0.5 if iou_match is None else iou_match

    media = state.resolve_media(str(source_kind), str(source_id))
    if media.kind != "image":
        raise APIError(400, f"{media.name!r} is not an image", code="BAD_REQUEST")

    def _run_side(cfg: dict[str, Any]) -> tuple[Detections, float, int, int]:
        mid = cfg.get("model_id")
        if not mid:
            raise APIError(400, "Each diff side requires model_id", code="BAD_REQUEST")
        entry = state.get_model(str(mid))
        try:
            img = _load_for(entry.detector, media.path)
        except (ValueError, FileNotFoundError, OSError) as exc:
            raise APIError(400, str(exc), code="BAD_REQUEST") from exc
        h, w = img.shape[:2]
        det, _, _ = _build_wrapped_detector(
            entry.detector,
            enhancers=cfg.get("enhancers") or {},
        )
        kw: dict[str, Any] = {}
        conf = _as_unit_float(cfg.get("conf"), "conf")
        iou = _as_unit_float(cfg.get("iou"), "iou")
        if conf is not None:
            kw["conf"] = conf
        if iou is not None:
            kw["iou"] = iou
        t0 = time.perf_counter()
        try:
            dets: Detections = _run_locked(entry, lambda: det(img, **kw))
        except ValueError as exc:
            raise APIError(400, str(exc), code="BAD_REQUEST") from exc
        ms = (time.perf_counter() - t0) * 1000.0
        return dets, float(ms), int(w), int(h)

    base_dets, base_ms, w, h = _run_side(baseline_cfg)
    cand_dets, cand_ms, _, _ = _run_side(candidate_cfg)

    base_ids, cand_ids = shared_class_ids(base_dets, cand_dets)
    matched, only_base, only_cand = box_match(
        base_dets.xyxy,
        base_ids,
        cand_dets.xyxy,
        cand_ids,
        iou_threshold=iou_match,
    )

    matches_out = [
        {
            "baseline_idx": int(i),
            "candidate_idx": int(j),
            "iou": float(m_iou),
            "score_delta": float(cand_dets.scores[j]) - float(base_dets.scores[i]),
            "same_class": True,
        }
        for i, j, m_iou in matched
    ]
    n_matched = len(matches_out)
    n_base = n_matched + len(only_base)
    if n_matched > 0:
        mean_iou = sum(m["iou"] for m in matches_out) / n_matched
        mean_score_delta = sum(m["score_delta"] for m in matches_out) / n_matched
    elif len(only_base) == 0 and len(only_cand) == 0:
        mean_iou = 1.0
        mean_score_delta = 0.0
    else:
        mean_iou = 0.0
        mean_score_delta = 0.0

    summary = {
        "num_images": 1,
        "total_matched": n_matched,
        "total_only_baseline": len(only_base),
        "total_only_candidate": len(only_cand),
        "miss_rate": (len(only_base) / n_base) if n_base > 0 else 0.0,
        "mean_iou": float(mean_iou),
        "mean_score_delta": float(mean_score_delta),
        "mean_baseline_ms": base_ms,
        "mean_candidate_ms": cand_ms,
    }

    return {
        "width": w,
        "height": h,
        "iou_match": float(iou_match),
        "baseline": {
            "latency_ms": base_ms,
            "boxes": base_dets.xyxy.tolist(),
            "scores": base_dets.scores.tolist(),
            "class_ids": base_dets.class_ids.tolist(),
            "class_names": base_dets.labels(),
        },
        "candidate": {
            "latency_ms": cand_ms,
            "boxes": cand_dets.xyxy.tolist(),
            "scores": cand_dets.scores.tolist(),
            "class_ids": cand_dets.class_ids.tolist(),
            "class_names": cand_dets.labels(),
        },
        "matches": matches_out,
        "baseline_only": [int(i) for i in only_base],
        "candidate_only": [int(j) for j in only_cand],
        "summary": summary,
    }


def _push_event(job: TrackJob, event: str, data: dict[str, Any]) -> bool:
    deadline = time.monotonic() + _TRACK_PUSH_TIMEOUT_S
    while not job.cancel_event.is_set():
        try:
            job.events.put((event, data), timeout=0.2)
            return True
        except queue.Full:
            if time.monotonic() >= deadline:
                _LOG.warning("Track job %s timed out pushing %s event; cancelling", job.id, event)
                job.cancel_event.set()
                return False
            continue
    return False


def _run_track_worker(
    job: TrackJob,
    entry: LoadedModelEntry,
    source_path: Path,
    *,
    tracker_kind: str,
    conf: float | None,
    iou: float | None,
    lost_seconds: float | None,
    max_frames: int | None,
    classes: list[str] | None,
    class_groups: Any,
    save_video: bool,
    fps_hint: float,
    total_frames: int | None = None,
) -> None:
    import odii

    writer = None
    jsonl_fh = None
    frames_iter = None
    count = 0
    latencies: list[float] = []
    tracks: dict[int, Counter[str]] = {}

    try:
        det, _, _ = _build_wrapped_detector(entry.detector, classes=classes)
        frames_iter = odii.track(
            det,
            str(source_path),
            tracker=tracker_kind,
            conf=conf,
            iou=iou,
            lost_seconds=lost_seconds,
            max_frames=max_frames,
            class_groups=class_groups,
        )

        if job.jsonl_path is not None:
            jsonl_fh = job.jsonl_path.open("w", encoding="utf-8")
            job.has_jsonl = True

        lock = nullcontext() if _concurrency_safe(entry.detector) else entry.lock
        while not job.cancel_event.is_set():
            try:
                with lock:
                    frame = next(frames_iter)
            except StopIteration:
                break

            found = frame.detections
            img = _display_image(entry.detector, frame.image)
            h, w = img.shape[:2]

            if save_video and job.mp4_path is not None:
                annotated = found.plot(img)
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*_TRACK_FOURCC)
                    opened = cv2.VideoWriter(str(job.mp4_path), fourcc, fps_hint, (w, h))
                    if opened.isOpened():
                        writer = opened
                        job.has_mp4 = True
                if writer is not None:
                    writer.write(annotated)

            if jsonl_fh is not None:
                line_obj = {
                    "index": int(frame.index),
                    "source": frame.source,
                    "timestamp": frame.timestamp,
                    **found.to_dict(),
                }
                jsonl_fh.write(json.dumps(line_obj) + "\n")
                jsonl_fh.flush()

            count += 1
            latencies.append(float(frame.latency_ms))
            tids = found.track_ids.tolist() if found.track_ids is not None else []
            labels = found.labels()
            for tid, label in zip(tids, labels):
                tracks.setdefault(int(tid), Counter())[label] += 1

            event_data = {
                "index": int(frame.index),
                "frame_count": total_frames,
                "fps": float(fps_hint),
                "timestamp": frame.timestamp,
                "latency_ms": float(frame.latency_ms),
                "width": int(w),
                "height": int(h),
                "jpeg_b64": _encode_preview_jpeg(img),
                "boxes": found.xyxy.tolist(),
                "scores": found.scores.tolist(),
                "class_ids": found.class_ids.tolist(),
                "class_names": labels,
                "track_ids": tids,
            }
            if not _push_event(job, "frame", event_data):
                break

        totals = Counter(cnt.most_common(1)[0][0] for cnt in tracks.values())
        done_payload = {
            "frames": count,
            "tracks": len(tracks),
            "per_class": dict(sorted(totals.items())),
            "median_latency_ms": float(np.median(latencies)) if latencies else None,
            "cancelled": job.cancel_event.is_set(),
            "has_mp4": job.has_mp4,
            "has_jsonl": job.has_jsonl,
        }
        job.done = True
        try:
            job.events.put(("done", done_payload), timeout=1.0)
        except queue.Full:
            pass
    except Exception as exc:  # noqa: BLE001
        job.done = True
        try:
            job.events.put(("error", {"error": str(exc)}), timeout=1.0)
        except queue.Full:
            pass
    finally:
        job.done = True
        if frames_iter is not None and hasattr(frames_iter, "close"):
            try:
                frames_iter.close()
            except Exception as exc:  # noqa: BLE001
                _LOG.debug("Error closing tracking iterator: %s", exc)
        if writer is not None:
            writer.release()
        if jsonl_fh is not None:
            jsonl_fh.close()
        try:
            job.events.put(None, timeout=1.0)
        except queue.Full:
            pass


def handle_track_start(state: StudioState, payload: dict[str, Any]) -> dict[str, Any]:
    model_id = payload.get("model_id")
    source_kind = payload.get("source_kind")
    source_id = payload.get("source_id")
    if not model_id or not source_kind or not source_id:
        raise APIError(
            400,
            "model_id, source_kind, and source_id are required",
            code="BAD_REQUEST",
        )

    _reject_ensemble(payload.get("enhancers"))
    entry = state.get_model(str(model_id))
    media = state.resolve_media(str(source_kind), str(source_id))
    tracker_kind = str(payload.get("tracker", "bytetrack"))
    if tracker_kind not in ("bytetrack", "cbiou", "botsort"):
        raise APIError(
            400,
            f"Unsupported tracker {tracker_kind!r}; expected bytetrack, cbiou, or botsort",
            code="BAD_REQUEST",
        )

    conf = _as_unit_float(payload.get("conf"), "conf")
    iou = _as_unit_float(payload.get("iou"), "iou")
    lost_seconds = _as_optional_float(payload.get("lost_seconds"), "lost_seconds")
    if lost_seconds is not None and lost_seconds < 0:
        raise APIError(400, "lost_seconds must be >= 0", code="BAD_REQUEST")
    max_frames = _as_optional_int(payload.get("max_frames"), "max_frames")
    classes = payload.get("classes")
    if classes is not None:
        if not isinstance(classes, list):
            raise APIError(400, "classes must be a list of class names", code="BAD_REQUEST")
        classes = [str(c) for c in classes]
    class_groups = payload.get("class_groups")
    save_video = bool(payload.get("save_video", False))

    job_id = uuid.uuid4().hex[:12]
    mp4_path = state.temp_path / f"track_{job_id}.mp4" if save_video else None
    jsonl_path = state.temp_path / f"track_{job_id}.jsonl"
    job = TrackJob(
        id=job_id,
        model_id=entry.id,
        source_name=media.name,
        events=queue.Queue(maxsize=_TRACK_QUEUE_MAX),
        mp4_path=mp4_path,
        jsonl_path=jsonl_path,
    )
    state.register_track_job(job)

    fps_hint = media.fps if (media.fps and media.fps > 0) else 30.0
    total_frames = media.frame_count
    if max_frames is not None and (total_frames is None or max_frames < total_frames):
        total_frames = max_frames
    thread = threading.Thread(
        target=_run_track_worker,
        args=(job, entry, media.path),
        kwargs={
            "tracker_kind": tracker_kind,
            "conf": conf,
            "iou": iou,
            "lost_seconds": lost_seconds,
            "max_frames": max_frames,
            "classes": classes,
            "class_groups": class_groups,
            "save_video": save_video,
            "fps_hint": fps_hint,
            "total_frames": total_frames,
        },
        name=f"odii-track-{job_id}",
        daemon=True,
    )
    job.thread = thread
    thread.start()
    return {"job_id": job_id}


def handle_track_cancel(state: StudioState, job_id: str) -> dict[str, Any]:
    state.cancel_track_job(job_id)
    return {"cancelled": True}


def handle_track_download(
    state: StudioState, job_id: str, fmt: str
) -> tuple[str, str, Path]:
    job = state.get_track_job(job_id)
    if fmt == "mp4":
        if not job.has_mp4 or job.mp4_path is None or not job.mp4_path.is_file():
            raise APIError(
                404,
                "Annotated MP4 is not available for this tracking job",
                code="NOT_FOUND",
            )
        return "video/mp4", f"track_{job_id}.mp4", job.mp4_path
    if fmt == "jsonl":
        if not job.has_jsonl or job.jsonl_path is None or not job.jsonl_path.is_file():
            raise APIError(
                404,
                "JSONL output is not available for this tracking job",
                code="NOT_FOUND",
            )
        return "application/x-ndjson", f"track_{job_id}.jsonl", job.jsonl_path
    raise APIError(
        400,
        f"Unsupported download format {fmt!r}; expected 'mp4' or 'jsonl'",
        code="BAD_REQUEST",
    )


def handle_track_frame(
    state: StudioState,
    query: dict[str, list[str]],
    content_type: str,
    body: bytes,
) -> dict[str, Any]:
    model_id = (query.get("model_id") or [""])[0].strip()
    if not model_id:
        raise APIError(400, "model_id query parameter is required", code="BAD_REQUEST")
    entry = state.get_model(model_id)

    session_id = (query.get("session_id") or [""])[0].strip() or None
    tracker_kind = (query.get("tracker") or ["bytetrack"])[0].strip() or "bytetrack"
    conf = _as_unit_float((query.get("conf") or [None])[0], "conf")
    if conf is None:
        conf = 0.4
    iou = _as_unit_float((query.get("iou") or [None])[0], "iou")
    lost_seconds = _as_optional_float((query.get("lost_seconds") or [None])[0], "lost_seconds")
    if lost_seconds is None:
        lost_seconds = 1.0
    if lost_seconds < 0:
        raise APIError(400, "lost_seconds must be >= 0", code="BAD_REQUEST")
    reset_raw = (query.get("reset") or ["0"])[0].strip().lower()
    reset = reset_raw in ("1", "true", "yes")

    if not body:
        raise APIError(400, "Empty frame body", code="BAD_REQUEST")

    if content_type.lower().startswith("multipart/form-data"):
        parsed = _parse_multipart_file(content_type, body)
        if parsed is None:
            raise APIError(400, "No image file in multipart frame body", code="BAD_REQUEST")
        image_bytes = parsed[1]
    else:
        image_bytes = body

    try:
        img = _decode_image(entry.detector, image_bytes)
    except Exception as exc:
        raise APIError(400, f"Could not decode frame: {exc}", code="BAD_REQUEST") from exc

    h, w = img.shape[:2]
    try:
        session = state.get_or_create_tracker_session(
            session_id,
            kind=tracker_kind,
            conf=conf,
            lost_seconds=lost_seconds,
            reset=reset,
        )
    except ValueError as exc:
        raise APIError(400, str(exc), code="BAD_REQUEST") from exc

    call_kwargs: dict[str, Any] = {"conf": session.tracker.low_conf}
    if iou is not None:
        call_kwargs["iou"] = iou

    t0 = time.perf_counter()
    try:
        raw_dets: Detections = _run_locked(entry, lambda: entry.detector(img, **call_kwargs))
    except ValueError as exc:
        raise APIError(400, str(exc), code="BAD_REQUEST") from exc
    latency_ms = (time.perf_counter() - t0) * 1000.0

    with session.lock:
        tracked = session.tracker.update(raw_dets, image=img)

    return {
        "session_id": session.id,
        "latency_ms": float(latency_ms),
        "width": int(w),
        "height": int(h),
        "boxes": tracked.xyxy.tolist(),
        "scores": tracked.scores.tolist(),
        "class_ids": tracked.class_ids.tolist(),
        "class_names": tracked.labels(),
        "track_ids": tracked.track_ids.tolist() if tracked.track_ids is not None else [],
    }


def handle_bench(state: StudioState, payload: dict[str, Any]) -> dict[str, Any]:
    import odii

    model_id = payload.get("model_id")
    if not model_id:
        raise APIError(400, "model_id is required", code="BAD_REQUEST")
    _reject_ensemble(payload.get("enhancers"))
    entry = state.get_model(str(model_id))

    source_kind = payload.get("source_kind")
    source_id = payload.get("source_id")
    images = None
    if source_kind and source_id:
        media = state.resolve_media(str(source_kind), str(source_id))
        if media.kind != "image":
            raise APIError(400, f"{media.name!r} is not an image", code="BAD_REQUEST")
        images = [str(media.path)]

    enhancer = payload.get("enhancer")
    det = entry.detector
    label = entry.label
    if enhancer == "tiled":
        det = odii.tiled(det)
        label = f"tiled({label})"
    elif enhancer == "tta":
        det = odii.tta(det)
        label = f"tta({label})"
    elif enhancer not in (None, ""):
        raise APIError(
            400,
            f"Unsupported enhancer {enhancer!r}; expected null, 'tiled', or 'tta'",
            code="BAD_REQUEST",
        )

    batch_sizes_raw = payload.get("batch_sizes") or [1]
    if not isinstance(batch_sizes_raw, list) or not batch_sizes_raw:
        raise APIError(400, "batch_sizes must be a non-empty list of ints", code="BAD_REQUEST")
    batch_sizes: list[int] = []
    for b in batch_sizes_raw:
        bi = _as_optional_int(b, "batch_sizes")
        if bi is None or bi < 1:
            raise APIError(400, f"batch_sizes values must be >= 1, got {b!r}", code="BAD_REQUEST")
        batch_sizes.append(bi)
    runs = _as_optional_int(payload.get("runs"), "runs")
    runs = 20 if runs is None else runs
    if runs < 1:
        raise APIError(400, "runs must be >= 1", code="BAD_REQUEST")
    warmup = _as_optional_int(payload.get("warmup"), "warmup")
    warmup = 3 if warmup is None else warmup
    if warmup < 0:
        raise APIError(400, "warmup must be >= 0", code="BAD_REQUEST")

    try:
        report = _run_locked(
            entry,
            lambda: odii.bench(
                {label: det},
                images,
                batch_sizes=batch_sizes,
                runs=runs,
                warmup=warmup,
            ),
        )
    except ValueError as exc:
        raise APIError(400, str(exc), code="BAD_REQUEST") from exc

    return {"report": report.to_dict()}


def handle_export_model(state: StudioState, payload: dict[str, Any]) -> dict[str, Any]:
    import odii

    model_id = payload.get("model_id")
    out_dir_raw = payload.get("out_dir")
    if not model_id or not out_dir_raw:
        raise APIError(400, "model_id and out_dir are required", code="BAD_REQUEST")

    if (
        importlib.util.find_spec("onnx") is None
        or importlib.util.find_spec("onnxruntime") is None
    ):
        raise APIError(
            400,
            'ONNX export requires onnx and onnxruntime; install with `pip install "pyodii[export]"`',
            code="MISSING_EXTRA",
        )

    entry = state.get_model(str(model_id))
    target_dir = _validate_export_dir(str(out_dir_raw))
    opset = _as_optional_int(payload.get("opset"), "opset")
    opset = 17 if opset is None else opset
    if opset < 1:
        raise APIError(400, "opset must be >= 1", code="BAD_REQUEST")
    half = bool(payload.get("half", False))
    verify = bool(payload.get("verify", True))
    force_fixed_size = bool(payload.get("force_fixed_size", False))

    verify_images = None
    v_kind = payload.get("verify_source_kind")
    v_id = payload.get("verify_source_id")
    if v_kind and v_id:
        media = state.resolve_media(str(v_kind), str(v_id))
        if media.kind != "image":
            raise APIError(400, "verify source must be an image", code="BAD_REQUEST")
        verify_images = [str(media.path)]

    try:
        out_path = _run_locked(
            entry,
            lambda: odii.export(
                entry.detector,
                target_dir,
                opset=opset,
                half=half,
                verify=verify,
                force_fixed_size=force_fixed_size,
                verify_images=verify_images,
            ),
        )
    except ImportError as exc:
        raise APIError(400, str(exc), code="MISSING_EXTRA") from exc
    except (TypeError, ValueError, AssertionError, AttributeError) as exc:
        raise APIError(400, str(exc), code="BAD_REQUEST") from exc

    manifest_path = Path(out_path) / "odii.json"
    onnx_path = Path(out_path) / "model.onnx"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    onnx_bytes = onnx_path.stat().st_size if onnx_path.is_file() else 0
    return {
        "out_dir": str(out_path),
        "manifest": manifest,
        "onnx_bytes": int(onnx_bytes),
        "verified": verify,
    }
