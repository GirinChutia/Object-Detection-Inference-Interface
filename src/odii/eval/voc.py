"""Pascal VOC: read a VOC folder, and download the VOC2007 test set. Torch-free."""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tarfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

VOC2007 = "voc2007"  # the dataset name that load_dataset downloads
_URL = "https://thor.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar"
_SHA256 = "6836888e2e01dca84577a849d339fa4f73e1e4f135d312430c4856b5609b4892"
_KEEP = ("Annotations/", "JPEGImages/", "ImageSets/Main/test.txt")


def is_voc(path: Path) -> bool:
    return voc_root(path) is not None


def voc_root(path: Path) -> Path | None:
    """The folder with Annotations and ImageSets/Main: ``path``, or its only VOC* child."""
    candidates = [path, *sorted(path.glob("VOC*")), *sorted(path.glob("VOCdevkit/VOC*"))]
    found = [
        p for p in candidates
        if (p / "Annotations").is_dir() and (p / "ImageSets" / "Main").is_dir()
    ]
    if len(found) > 1 and found[0] != path:
        names = ", ".join(p.name for p in found)
        raise ValueError(f"{path} holds more than one VOC dataset ({names}); pass one of them")
    return found[0] if found else None


def read_split(root: Path, split: str | None) -> tuple[list[dict], list[str], str]:
    """Rows for each image of a split, the class names in it, and the split's name.

    Boxes become 0-based xyxy: VOC pixel indices start at 1 and include both ends.
    """
    lists = root / "ImageSets" / "Main"
    if split is None:
        split = "test" if (lists / "test.txt").is_file() else "val"
    listing = lists / f"{split}.txt"
    if not listing.is_file():
        # class lists such as cat_test.txt aren't splits
        have = sorted(p.stem for p in lists.glob("*.txt") if "_" not in p.stem)
        raise ValueError(f"{root}: no '{split}' split (available: {', '.join(have) or 'none'})")
    rows = []
    for line in listing.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(_read_xml(root, line.split()[0]))
    if not rows:
        raise ValueError(f"{listing}: no images listed")
    names = sorted({name for row in rows for name in row["names"]})
    if not names:
        raise ValueError(f"{root}: the '{split}' split has no labeled objects")
    return rows, names, split


def _read_xml(root: Path, stem: str) -> dict:
    path = root / "Annotations" / f"{stem}.xml"
    if not path.is_file():
        raise FileNotFoundError(f"VOC annotation file not found: {path}")
    try:
        doc = ET.parse(path).getroot()
        image = root / "JPEGImages" / (doc.findtext("filename") or f"{stem}.jpg").strip()
        if not image.is_file():
            image = root / "JPEGImages" / f"{stem}.jpg"
        names, boxes, difficult = [], [], []
        for obj in doc.findall("object"):
            x1, y1, x2, y2 = (
                float(obj.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax")
            )
            if not all(np.isfinite((x1, y1, x2, y2))) or x2 < x1 or y2 < y1:
                raise ValueError(f"bad box {(x1, y1, x2, y2)}")
            names.append(obj.findtext("name").strip())
            boxes.append((x1 - 1, y1 - 1, x2, y2))
            difficult.append((obj.findtext("difficult") or "0").strip() == "1")
        size = tuple(int(doc.findtext(f"size/{k}") or 0) for k in ("width", "height"))
    except (ET.ParseError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"{path}: not a valid VOC annotation ({exc})") from exc
    if not image.is_file():
        raise FileNotFoundError(f"{path}: image not found: {image}")
    return {"image": image, "size": size, "names": names, "boxes": boxes, "difficult": difficult}


def _cache_root() -> Path:
    root = os.environ.get("ODII_CACHE_DIR")
    return Path(root) if root else Path.home() / ".cache" / "odii"


def download_voc2007(folder: Path | None = None) -> Path:
    """The VOC2007 test folder, downloaded and checked on first use (430 MB)."""
    folder = folder or _cache_root() / "datasets"
    target = folder / "VOC2007"
    if target.is_dir():
        return target
    folder.mkdir(parents=True, exist_ok=True)
    staging = folder / f".VOC2007.tmp-{os.getpid()}"
    staging.mkdir()
    try:
        archive = staging / "test.tar"
        print(f"downloading the VOC2007 test set (430 MB) to {target}", file=sys.stderr)
        _fetch(_URL, archive)
        _unpack(archive, staging / "VOC2007")
        os.replace(staging / "VOC2007", target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return target


def _fetch(url: str, path: Path) -> None:
    digest = hashlib.sha256()
    tty = sys.stderr.isatty()
    with urllib.request.urlopen(url, timeout=60) as src, path.open("wb") as dst:
        total, done = int(src.headers.get("Content-Length") or 0), 0
        while chunk := src.read(1 << 20):
            dst.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            if tty and total:
                print(f"\r{done * 100 // total}%", end="", file=sys.stderr, flush=True)
    if tty:
        print(file=sys.stderr)
    if digest.hexdigest() != _SHA256:
        raise ValueError(f"{url}: the download is incomplete or has changed; try again")


def _unpack(archive: Path, target: Path) -> None:
    """Copy only the files evaluation needs. Names come from this module, not the archive."""
    prefix = "VOCdevkit/VOC2007/"
    with tarfile.open(archive) as tar:
        for member in tar:
            rel = member.name.removeprefix(prefix)
            keep = next((k for k in _KEEP if rel.startswith(k)), None)
            if not member.isfile() or rel == member.name or keep is None:
                continue
            folder = target / (keep if keep.endswith("/") else Path(keep).parent)
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / Path(rel).name).open("wb") as dst:
                shutil.copyfileobj(tar.extractfile(member), dst)
