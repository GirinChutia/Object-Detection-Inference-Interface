"""Labelled detection datasets for ``odii.evaluate``: COCO JSON, YOLO and Pascal VOC layouts.

Torch-free: numpy, OpenCV (image sizes only) and PyYAML.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_DATA_YAML_NAMES = ("data.yaml", "data.yml", "dataset.yaml")


@dataclass(frozen=True, eq=False)
class EvalImage:
    """One image and its ground-truth boxes; the per-box arrays are row-aligned."""

    id: int
    path: Path
    width: int
    height: int
    boxes: np.ndarray  # (N, 4) float64 xyxy in pixels
    class_ids: np.ndarray  # (N,) int64, index into EvalDataset.class_names
    crowd: np.ndarray  # (N,) bool
    area: np.ndarray  # (N,) float64


@dataclass(eq=False)
class EvalDataset:
    images: list[EvalImage]
    class_names: list[str]
    source: str

    def __post_init__(self) -> None:
        # classes are matched and reported by name, so a repeated name would merge two classes
        repeated = sorted({n for n in self.class_names if self.class_names.count(n) > 1})
        if repeated:
            raise ValueError(f"{self.source}: repeated class names: {repeated[:5]}")

    def __len__(self) -> int:
        return len(self.images)

    @property
    def num_annotations(self) -> int:
        return sum(len(img.boxes) for img in self.images)

    @property
    def fingerprint(self) -> str:
        # Boxes are rounded to 1e-6 px: xywh -> xyxy -> xywh is not bit-exact in float64,
        # and a COCO round trip must keep the same fingerprint. -0.0 is folded into 0.0.
        h = hashlib.sha256()
        header = {
            "classes": list(self.class_names),
            "images": [
                [img.id, img.path.name, img.width, img.height, len(img.boxes)]
                for img in self.images
            ],
        }
        h.update(json.dumps(header, separators=(",", ":")).encode("utf-8"))
        for img in self.images:
            h.update((np.round(img.boxes, 6) + 0.0).astype("<f8").tobytes())
            h.update(img.class_ids.astype("<i8").tobytes())
            h.update(img.crowd.astype(np.uint8).tobytes())
            h.update(img.area.astype("<f8").tobytes())
        return h.hexdigest()

    def subset(self, n: int, seed: int = 0) -> EvalDataset:
        """Random images without replacement, in their original order."""
        if n < 1:
            raise ValueError(f"subset size must be at least 1, got {n}")
        if n >= len(self.images):
            picked = list(self.images)
        else:
            idx = sorted(random.Random(seed).sample(range(len(self.images)), n))
            picked = [self.images[i] for i in idx]
        return EvalDataset(images=picked, class_names=list(self.class_names), source=self.source)

    def to_coco_dict(self) -> dict[str, Any]:
        images: list[dict[str, Any]] = []
        annotations: list[dict[str, Any]] = []
        for img in self.images:
            images.append(
                {
                    "id": int(img.id),
                    "file_name": img.path.name,
                    "width": int(img.width),
                    "height": int(img.height),
                }
            )
            for box, cls, crowd, area in zip(img.boxes, img.class_ids, img.crowd, img.area):
                x1, y1, x2, y2 = (float(v) for v in box)
                annotations.append(
                    {
                        "id": len(annotations) + 1,
                        "image_id": int(img.id),
                        "category_id": int(cls) + 1,
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "area": float(area),
                        "iscrowd": int(bool(crowd)),
                    }
                )
        categories = [{"id": i + 1, "name": name} for i, name in enumerate(self.class_names)]
        return {"images": images, "annotations": annotations, "categories": categories}

    @classmethod
    def from_coco(
        cls, annotations: str | Path, images_dir: str | Path | None = None
    ) -> EvalDataset:
        """Load a COCO instances JSON. Image files resolve under ``images_dir``, which
        defaults to the JSON's own folder; ``images_dir/basename`` is the fallback."""
        ann_path = _abs(Path(annotations))
        if not ann_path.is_file():
            raise FileNotFoundError(f"COCO annotation file not found: {ann_path}")
        try:
            with ann_path.open(encoding="utf-8") as fh:
                doc = json.load(fh)
        except ValueError as exc:  # JSONDecodeError and UnicodeDecodeError
            raise ValueError(f"{ann_path}: not valid JSON ({exc})") from exc
        if not isinstance(doc, dict):
            raise ValueError(f"{ann_path}: top level must be a JSON object")  # noqa: TRY004
        for key in ("images", "annotations", "categories"):
            if key not in doc:
                raise ValueError(f"{ann_path}: missing key '{key}'")
            if not isinstance(doc[key], list):
                raise ValueError(f"{ann_path}: '{key}' must be a list")  # noqa: TRY004
        if not doc["images"]:
            raise ValueError(f"{ann_path}: no images")

        # category order is by id; the class index is the position in that order
        names_by_id: dict[int, str] = {}
        for k, cat in enumerate(doc["categories"]):
            where = f"{ann_path}: categories[{k}]"
            cid = _as_int(_field(cat, "id", where), f"{where}.id")
            name = _field(cat, "name", where)
            if not isinstance(name, str):
                raise ValueError(f"{where}.name must be a string, got {name!r}")  # noqa: TRY004
            if cid in names_by_id:
                raise ValueError(f"{ann_path}: duplicate category id {cid}")
            names_by_id[cid] = name
        cat_order = sorted(names_by_id)
        class_index = {cid: i for i, cid in enumerate(cat_order)}
        class_names = [names_by_id[cid] for cid in cat_order]

        base = _abs(Path(images_dir)) if images_dir is not None else ann_path.parent
        image_rows: list[tuple[int, Path, tuple[int, int] | None]] = []
        missing: list[Path] = []
        seen: set[int] = set()
        for k, img in enumerate(doc["images"]):
            where = f"{ann_path}: images[{k}]"
            iid = _as_int(_field(img, "id", where), f"{where}.id")
            if iid in seen:
                raise ValueError(f"{ann_path}: duplicate image id {iid}")
            seen.add(iid)
            fname = _field(img, "file_name", where)
            if not isinstance(fname, str) or not fname:
                raise ValueError(f"{where}.file_name must be a non-empty string")
            resolved = base / fname
            if not resolved.is_file():
                resolved = base / Path(fname).name
            if not resolved.is_file():
                missing.append(base / fname)
            size = None
            if img.get("width") is not None and img.get("height") is not None:
                size = (
                    _positive_int(img["width"], f"{where}.width"),
                    _positive_int(img["height"], f"{where}.height"),
                )
            image_rows.append((iid, resolved, size))
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} of {len(image_rows)} image files missing under {base}; "
                f"first missing: {missing[0]}"
            )

        per_image: dict[int, list[tuple[float, float, float, float, int, bool, float]]] = {
            iid: [] for iid, _, _ in image_rows
        }
        for k, ann in enumerate(doc["annotations"]):
            where = f"{ann_path}: annotations[{k}]"
            img_id = _as_int(_field(ann, "image_id", where), f"{where}.image_id")
            if img_id not in per_image:
                raise ValueError(f"{where} refers to unknown image_id {img_id}")
            cat_id = _as_int(_field(ann, "category_id", where), f"{where}.category_id")
            if cat_id not in class_index:
                raise ValueError(f"{where} refers to unknown category_id {cat_id}")
            bbox = _field(ann, "bbox", where)
            if not isinstance(bbox, list) or len(bbox) != 4:
                raise ValueError(f"{where}.bbox must be [x, y, width, height]")
            x, y, w, h = (_as_float(v, f"{where}.bbox") for v in bbox)
            if w < 0 or h < 0:
                raise ValueError(f"{where}.bbox has a negative width or height")
            if ann.get("area") is not None:
                area = _as_float(ann["area"], f"{where}.area")
            else:
                area = w * h
            crowd = ann.get("iscrowd")
            if crowd is None:
                crowd = 0
            if crowd not in (0, 1):
                raise ValueError(f"{where}.iscrowd must be 0 or 1, got {crowd!r}")
            per_image[img_id].append((x, y, x + w, y + h, class_index[cat_id], bool(crowd), area))

        images: list[EvalImage] = []
        for iid, resolved, size in image_rows:
            width, height = size if size is not None else _image_size(resolved)
            rows = per_image[iid]
            images.append(
                EvalImage(
                    id=iid,
                    path=resolved,
                    width=width,
                    height=height,
                    boxes=np.array([r[:4] for r in rows], dtype=np.float64).reshape(-1, 4),
                    class_ids=np.array([r[4] for r in rows], dtype=np.int64),
                    crowd=np.array([r[5] for r in rows], dtype=bool),
                    area=np.array([r[6] for r in rows], dtype=np.float64),
                )
            )
        return cls(images=images, class_names=class_names, source=str(annotations))

    @classmethod
    def from_yolo(cls, path: str | Path, split: str = "val") -> EvalDataset:
        """Load a YOLO data.yaml, or a dataset folder holding exactly one data.yaml.

        ``images_dir`` does not apply here; the image and label locations come from the YAML.
        """
        given = Path(path)
        if given.is_dir():
            found = [given / n for n in _DATA_YAML_NAMES if (given / n).is_file()]
            if len(found) != 1:
                raise ValueError(
                    f"{given}: expected exactly one of {', '.join(_DATA_YAML_NAMES)}, "
                    f"found {len(found)}"
                )
            yaml_path = found[0]
        else:
            yaml_path = given
        yaml_path = _abs(yaml_path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"YOLO data file not found: {yaml_path}")
        try:
            with yaml_path.open(encoding="utf-8") as fh:
                data = yaml.safe_load(fh)  # never runs a `download` key
        except (yaml.YAMLError, ValueError) as exc:
            raise ValueError(f"{yaml_path}: not valid YAML ({exc})") from exc
        if not isinstance(data, dict):
            raise ValueError(f"{yaml_path}: top level must be a mapping")  # noqa: TRY004
        if "names" not in data:
            raise ValueError(f"{yaml_path}: missing key 'names'")
        class_names = _yolo_names(data["names"], yaml_path)
        if split not in data:
            raise ValueError(
                f"{yaml_path}: no '{split}' key (available: {', '.join(map(str, data))})"
            )

        root = yaml_path.parent
        if data.get("path") is not None:
            if not isinstance(data["path"], str):
                raise ValueError(f"{yaml_path}: 'path' must be a string")
            root = _join(root, data["path"])
        root = _abs(root)

        entries = data[split]
        if isinstance(entries, str):
            entries = [entries]
        if not isinstance(entries, list) or not all(isinstance(e, str) for e in entries):
            raise ValueError(f"{yaml_path}: '{split}' must be a path or a list of paths")

        exts = _image_exts()
        found_paths: set[Path] = set()
        for entry in entries:
            ep = _join(root, entry)
            if ep.is_dir():
                found_paths.update(
                    p for p in ep.rglob("*") if p.is_file() and p.suffix.lower() in exts
                )
            elif ep.is_file() and ep.suffix.lower() == ".txt":
                for line in ep.read_text(encoding="utf-8").splitlines():
                    item = line.strip()
                    if item:
                        found_paths.add(_join(root, item))
            else:
                raise FileNotFoundError(
                    f"{yaml_path}: '{split}' entry is neither a directory nor a .txt list "
                    f"that exists: {ep}"
                )
        missing = sorted(p for p in found_paths if not p.is_file())
        if missing:
            raise FileNotFoundError(
                f"{yaml_path}: {len(missing)} image files listed under '{split}' are missing; "
                f"first missing: {missing[0]}"
            )
        image_paths = sorted(found_paths)
        if not image_paths:
            raise ValueError(f"{yaml_path}: no images found under '{split}'")
        if not any(_label_path(p).is_file() for p in image_paths):
            raise ValueError(
                f"{yaml_path}: no label files found for {len(image_paths)} images; "
                f"expected labels at {_label_path(image_paths[0])}"
            )

        images: list[EvalImage] = []
        num_classes = len(class_names)
        for image_id, image_path in enumerate(image_paths, start=1):
            width, height = _image_size(image_path)
            label = _label_path(image_path)
            if label.is_file():
                boxes, class_ids = _read_yolo_label(label, width, height, num_classes)
            else:
                boxes = np.zeros((0, 4), dtype=np.float64)
                class_ids = np.zeros((0,), dtype=np.int64)
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            images.append(
                EvalImage(
                    id=image_id,
                    path=image_path,
                    width=width,
                    height=height,
                    boxes=boxes,
                    class_ids=class_ids,
                    crowd=np.zeros(len(boxes), dtype=bool),
                    area=area.astype(np.float64),
                )
            )
        return cls(images=images, class_names=class_names, source=str(path))


    @classmethod
    def from_voc(cls, path: str | Path, split: str | None = None) -> EvalDataset:
        """Load a Pascal VOC folder, which has Annotations, ImageSets/Main and JPEGImages.

        ``split`` defaults to "test" if the folder has that list, else "val". Objects marked
        difficult are kept as crowd boxes, so finding or missing one doesn't change the score.
        """
        from . import voc

        root = voc.voc_root(_abs(Path(path)))
        if root is None:
            raise ValueError(f"{path}: not a VOC folder (needs Annotations and ImageSets/Main)")
        rows, class_names, _ = voc.read_split(root, split)
        index = {name: i for i, name in enumerate(class_names)}
        images = []
        for image_id, row in enumerate(rows, start=1):
            width, height = row["size"] if min(row["size"]) > 0 else _image_size(row["image"])
            boxes = np.array(row["boxes"], dtype=np.float64).reshape(-1, 4)
            images.append(
                EvalImage(
                    id=image_id,
                    path=row["image"],
                    width=width,
                    height=height,
                    boxes=boxes,
                    class_ids=np.array([index[n] for n in row["names"]], dtype=np.int64),
                    crowd=np.array(row["difficult"], dtype=bool),
                    area=(boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
                )
            )
        return cls(images=images, class_names=class_names, source=str(path))


def load_dataset(
    data: EvalDataset | str | Path,
    images_dir: str | Path | None = None,
    split: str | None = None,
) -> EvalDataset:
    """Dispatch on the input: EvalDataset as is, .json as COCO, .yaml/.yml or a folder as YOLO
    or Pascal VOC. The name "voc2007" downloads the VOC2007 test set on first use.

    ``images_dir`` is for COCO only: the other formats say where their images are. ``split``
    defaults to "val" for YOLO; for VOC, see :meth:`EvalDataset.from_voc`.
    """
    if isinstance(data, EvalDataset):
        return data
    from . import voc

    path = Path(data)
    if str(data).lower() == voc.VOC2007 and not path.exists():
        if split not in (None, "test"):
            raise ValueError(f"{data} has only a test split, got split={split!r}")
        path = voc.download_voc2007()
    suffix = path.suffix.lower()
    if images_dir is not None and (path.is_dir() or suffix in (".yaml", ".yml")):
        raise ValueError(f"{path}: images_dir only applies to COCO .json files")
    if path.is_dir():
        if voc.is_voc(path):
            return EvalDataset.from_voc(path, split)
        return EvalDataset.from_yolo(path, split or "val")
    if suffix == ".json":
        return EvalDataset.from_coco(path, images_dir)
    if suffix in (".yaml", ".yml"):
        return EvalDataset.from_yolo(path, split or "val")
    raise ValueError(
        f"{path}: unsupported dataset; expected a COCO .json, a YOLO .yaml/.yml, "
        "a dataset directory or voc2007"
    )


def _abs(path: Path) -> Path:
    return path if path.is_absolute() else Path.cwd() / path


def _join(root: Path, entry: str) -> Path:
    p = Path(entry)
    return p if p.is_absolute() else root / p


def _image_exts() -> frozenset[str]:
    # lazy: keeps the stream/pipeline stack out of this module's import path
    from odii.io.stream import _IMAGE_EXTS

    return _IMAGE_EXTS


def _image_size(path: Path) -> tuple[int, int]:
    """(width, height) as ``odii.pipeline.read_image`` sees it (IMREAD_COLOR)."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"{path}: could not decode image")
    return int(img.shape[1]), int(img.shape[0])


def _field(obj: Any, key: str, where: str) -> Any:
    if not isinstance(obj, dict):
        raise ValueError(f"{where}: expected a JSON object")  # noqa: TRY004
    if key not in obj:
        raise ValueError(f"{where}: missing key '{key}'")
    return obj[key]


def _as_int(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be an integer, got {value!r}")  # noqa: TRY004
    if isinstance(value, float) and not (math.isfinite(value) and value.is_integer()):
        raise ValueError(f"{what} must be an integer, got {value!r}")
    return int(value)


def _positive_int(value: Any, what: str) -> int:
    v = _as_int(value, what)
    if v < 1:
        raise ValueError(f"{what} must be positive, got {value!r}")
    return v


def _as_float(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a finite number, got {value!r}")  # noqa: TRY004
    if not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number, got {value!r}")
    return float(value)


def _yolo_names(raw: Any, yaml_path: Path) -> list[str]:
    if isinstance(raw, list):
        names = list(raw)
    elif isinstance(raw, dict):
        if not all(isinstance(k, int) and not isinstance(k, bool) for k in raw):
            raise ValueError(f"{yaml_path}: 'names' mapping keys must be integers")
        keys = sorted(raw)
        if keys != list(range(len(raw))):
            raise ValueError(f"{yaml_path}: 'names' keys must be 0..{len(raw) - 1} with no gaps")
        names = [raw[k] for k in keys]
    else:
        raise ValueError(f"{yaml_path}: 'names' must be a list or a mapping")  # noqa: TRY004
    if not names:
        raise ValueError(f"{yaml_path}: 'names' is empty")
    for n in names:
        if isinstance(n, bool) or not isinstance(n, (str, int, float)):
            raise ValueError(f"{yaml_path}: class name {n!r} is not a string")  # noqa: TRY004
    return [str(n) for n in names]


def _label_path(image: Path) -> Path:
    """Replace the LAST ``images`` directory component with ``labels``, suffix .txt."""
    parts = list(image.parts)
    idx = max((i for i, p in enumerate(parts[:-1]) if p == "images"), default=None)
    if idx is None:
        return image.with_suffix(".txt")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def _parse_class(token: str, where: str, num_classes: int) -> int:
    try:
        cls = int(token)
    except ValueError:
        raise ValueError(f"{where}: class id {token!r} is not an integer") from None
    if not 0 <= cls < num_classes:
        raise ValueError(f"{where}: class id {cls} is out of range 0..{num_classes - 1}")
    return cls


def _parse_float(token: str, where: str) -> float:
    try:
        value = float(token)
    except ValueError:
        raise ValueError(f"{where}: {token!r} is not a number") from None
    if not math.isfinite(value):
        raise ValueError(f"{where}: {token!r} is not finite")
    return value


def _read_yolo_label(
    label: Path, width: int, height: int, num_classes: int
) -> tuple[np.ndarray, np.ndarray]:
    try:
        text = label.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label}: not UTF-8 text ({exc})") from exc
    boxes: list[tuple[float, float, float, float]] = []
    classes: list[int] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        tokens = line.split()
        if not tokens:
            continue
        where = f"{label}:{lineno}"
        cls = _parse_class(tokens[0], where, num_classes)
        vals = [_parse_float(t, where) for t in tokens[1:]]
        if len(tokens) == 5:
            cx, cy, bw, bh = vals
            if bw < 0 or bh < 0:
                raise ValueError(f"{where}: negative width or height")
            box = (
                (cx - bw / 2) * width,
                (cy - bh / 2) * height,
                (cx + bw / 2) * width,
                (cy + bh / 2) * height,
            )
        elif len(tokens) > 5 and len(vals) >= 6 and len(vals) % 2 == 0:
            xs, ys = vals[0::2], vals[1::2]
            box = (min(xs) * width, min(ys) * height, max(xs) * width, max(ys) * height)
        else:
            raise ValueError(
                f"{where}: expected 'cls cx cy w h' or a polygon 'cls x1 y1 x2 y2 ...' "
                f"with at least 3 points, got {len(tokens)} values"
            )
        boxes.append(box)
        classes.append(cls)
    return (
        np.array(boxes, dtype=np.float64).reshape(-1, 4),
        np.array(classes, dtype=np.int64),
    )
