from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from odii.eval.dataset import EvalDataset, load_dataset

YAML = "path: .\nnames: [cat, dog]\nval: images/val\n"


def _png(path: Path, width: int, height: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.zeros((height, width, 3), np.uint8))
    return path


def _coco_doc() -> dict:
    return {
        "images": [
            {"id": 7, "file_name": "a.png", "width": 100, "height": 80},
            {"id": 3, "file_name": "b.png", "width": 50, "height": 40},
        ],
        "categories": [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}],
        "annotations": [
            {"id": 1, "image_id": 7, "category_id": 2, "bbox": [10, 20, 30, 40], "iscrowd": 0},
            {"id": 2, "image_id": 3, "category_id": 1, "bbox": [1, 2, 3, 4], "iscrowd": 0},
        ],
    }


@pytest.fixture
def coco_root(tmp_path: Path) -> Path:
    root = tmp_path / "coco"
    _png(root / "a.png", 100, 80)
    _png(root / "b.png", 50, 40)
    return root


def _write_coco(root: Path, doc: dict, name: str = "instances.json") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _yolo(
    root: Path,
    images: dict[str, tuple[int, int]],
    labels: dict[str, str | bytes] | None = None,
    yaml_text: str = YAML,
) -> Path:
    for rel, (w, h) in images.items():
        _png(root / rel, w, h)
    for rel, text in (labels or {}).items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    root.mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(yaml_text, encoding="utf-8")
    return root / "data.yaml"


# ---- COCO -------------------------------------------------------------------


def test_coco_categories_sorted_by_id_and_annotation_order_kept(coco_root):
    doc = _coco_doc()
    doc["categories"] = [
        {"id": 18, "name": "cat"},
        {"id": 1, "name": "dog"},
        {"id": 3, "name": "bird"},
    ]
    doc["annotations"] = [
        {"id": 1, "image_id": 7, "category_id": 18, "bbox": [0, 0, 10, 10]},
        {"id": 2, "image_id": 7, "category_id": 1, "bbox": [5, 5, 10, 10]},
        {"id": 3, "image_id": 7, "category_id": 3, "bbox": [9, 9, 10, 10]},
    ]
    ds = EvalDataset.from_coco(_write_coco(coco_root, doc))
    assert ds.class_names == ["dog", "bird", "cat"]
    img = ds.images[0]
    assert img.class_ids.tolist() == [2, 0, 1]
    assert img.boxes[:, 0].tolist() == [0.0, 5.0, 9.0]


def test_coco_image_ids_not_positional(coco_root):
    ds = EvalDataset.from_coco(_write_coco(coco_root, _coco_doc()))
    assert [img.id for img in ds.images] == [7, 3]
    assert [img.path.name for img in ds.images] == ["a.png", "b.png"]
    assert ds.images[0].boxes.tolist() == [[10.0, 20.0, 40.0, 60.0]]
    assert ds.images[1].boxes.tolist() == [[1.0, 2.0, 4.0, 6.0]]
    assert ds.images[0].class_ids.tolist() == [1]
    assert ds.images[1].class_ids.tolist() == [0]


def test_coco_xywh_converted_to_xyxy_keeping_precision(coco_root):
    doc = _coco_doc()
    doc["annotations"][0]["bbox"] = [10.5, 20.25, 30.125, 40.1]
    ds = EvalDataset.from_coco(_write_coco(coco_root, doc))
    assert ds.images[0].boxes[0].tolist() == pytest.approx([10.5, 20.25, 40.625, 60.35])
    assert ds.images[0].boxes.dtype == np.float64


def test_coco_missing_size_is_read_from_image(coco_root):
    doc = _coco_doc()
    del doc["images"][0]["width"], doc["images"][0]["height"]
    _png(coco_root / "a.png", 40, 30)
    ds = EvalDataset.from_coco(_write_coco(coco_root, doc))
    assert (ds.images[0].width, ds.images[0].height) == (40, 30)
    assert (ds.images[1].width, ds.images[1].height) == (50, 40)


def test_coco_keeps_images_without_annotations(coco_root):
    doc = _coco_doc()
    doc["images"].append({"id": 9, "file_name": "c.png", "width": 5, "height": 5})
    _png(coco_root / "c.png", 5, 5)
    ds = EvalDataset.from_coco(_write_coco(coco_root, doc))
    empty = ds.images[2]
    assert len(ds) == 3 and empty.id == 9
    assert empty.boxes.shape == (0, 4) and empty.class_ids.shape == (0,)
    assert empty.crowd.dtype == bool and empty.area.dtype == np.float64
    assert ds.num_annotations == 2


def test_coco_area_and_iscrowd(coco_root):
    doc = _coco_doc()
    doc["annotations"][0]["area"] = 999.5
    doc["annotations"][1]["iscrowd"] = 1
    ds = EvalDataset.from_coco(_write_coco(coco_root, doc))
    assert ds.images[0].area.tolist() == [999.5]
    assert ds.images[0].crowd.tolist() == [False]
    assert ds.images[1].area.tolist() == [12.0]  # 3 * 4 when "area" is absent
    assert ds.images[1].crowd.tolist() == [True]


def test_coco_default_images_dir_is_json_folder(coco_root):
    ds = EvalDataset.from_coco(_write_coco(coco_root, _coco_doc()))
    assert ds.images[0].path == coco_root / "a.png"


def test_coco_images_dir_with_basename_fallback(tmp_path):
    images = tmp_path / "imgs"
    _png(images / "a.png", 100, 80)
    _png(images / "b.png", 50, 40)
    doc = _coco_doc()
    doc["images"][0]["file_name"] = "train/a.png"  # not there: fall back to a.png
    ann = _write_coco(tmp_path / "ann", doc)
    ds = EvalDataset.from_coco(ann, images_dir=images)
    assert ds.images[0].path == images / "a.png"
    assert ds.images[1].path == images / "b.png"


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d.pop("images"), "missing key 'images'"),
        (lambda d: d.pop("categories"), "missing key 'categories'"),
        (lambda d: d.pop("annotations"), "missing key 'annotations'"),
        (
            lambda d: d["annotations"].append(
                {"image_id": 99, "category_id": 1, "bbox": [0, 0, 1, 1]}
            ),
            "unknown image_id 99",
        ),
        (
            lambda d: d["annotations"].append(
                {"image_id": 7, "category_id": 5, "bbox": [0, 0, 1, 1]}
            ),
            "unknown category_id 5",
        ),
        (lambda d: d["images"].append({"id": 7, "file_name": "a.png"}), "duplicate image id 7"),
        (lambda d: d["categories"].append({"id": 1, "name": "x"}), "duplicate category id 1"),
        (lambda d: d["annotations"][0].update(bbox=[1, 2, 3]), "bbox must be"),
        (lambda d: d["annotations"][0].update(bbox=[1, 2, -3, 4]), "negative width"),
        (lambda d: d["annotations"][0].update(bbox=[1, 2, float("nan"), 4]), "finite"),
        (lambda d: d["annotations"][0].update(area=float("inf")), "finite"),
        (lambda d: d["annotations"][0].update(iscrowd=2), "iscrowd must be 0 or 1"),
        (lambda d: d.update(images=[]), "no images"),
        (lambda d: d["images"][0].update(id="7"), "must be an integer"),
    ],
)
def test_coco_structural_errors(coco_root, mutate, message):
    doc = _coco_doc()
    mutate(doc)
    with pytest.raises(ValueError, match=re.escape(message)):
        EvalDataset.from_coco(_write_coco(coco_root, doc))


def test_coco_invalid_json_names_file(coco_root):
    path = coco_root / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="broken.json"):
        EvalDataset.from_coco(path)


def test_coco_missing_images_reports_first_and_count(coco_root):
    doc = _coco_doc()
    doc["images"].append({"id": 11, "file_name": "missing1.png", "width": 1, "height": 1})
    doc["images"].append({"id": 12, "file_name": "missing2.png", "width": 1, "height": 1})
    with pytest.raises(FileNotFoundError, match=r"2 of 4 image files missing") as info:
        EvalDataset.from_coco(_write_coco(coco_root, doc))
    assert "missing1.png" in str(info.value)


def test_coco_missing_annotation_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        EvalDataset.from_coco(tmp_path / "nope.json")


def test_coco_to_dict_roundtrip_is_lossless(coco_root):
    rng = np.random.default_rng(0)
    _png(coco_root / "c.png", 300, 200)
    doc = _coco_doc()
    doc["images"].append({"id": 9, "file_name": "c.png", "width": 300, "height": 200})
    doc["categories"].append({"id": 18, "name": "bird"})
    for k in range(40):
        x, y = rng.uniform(0, 200, 2)
        w, h = rng.uniform(1, 90, 2)
        doc["annotations"].append(
            {
                "id": 100 + k,
                "image_id": [7, 3, 9][k % 3],
                "category_id": [1, 2, 18][k % 3],
                "bbox": [float(x), float(y), float(w), float(h)],
                "area": float(w * h * 0.5),
                "iscrowd": k % 5 == 0,
            }
        )
    ds = EvalDataset.from_coco(_write_coco(coco_root, doc))
    out = coco_root / "roundtrip"
    out.mkdir()
    coco = ds.to_coco_dict()
    text = json.dumps(coco)  # must be plain Python types
    _write_coco(out, json.loads(text))
    back = EvalDataset.from_coco(out / "instances.json", images_dir=coco_root)

    assert back.class_names == ds.class_names == ["cat", "dog", "bird"]
    assert [i.id for i in back.images] == [i.id for i in ds.images]
    for a, b in zip(ds.images, back.images):
        assert (a.width, a.height) == (b.width, b.height)
        np.testing.assert_allclose(a.boxes, b.boxes, rtol=0, atol=1e-9)
        assert a.class_ids.tolist() == b.class_ids.tolist()
        assert a.crowd.tolist() == b.crowd.tolist()
        assert a.area.tolist() == b.area.tolist()
    assert back.fingerprint == ds.fingerprint
    assert [c["id"] for c in coco["categories"]] == [1, 2, 3]
    ids = [a["id"] for a in coco["annotations"]]
    assert ids == list(range(1, len(ids) + 1))
    x1, y1, x2, y2 = ds.images[0].boxes[0]
    assert coco["annotations"][0]["bbox"] == pytest.approx([x1, y1, x2 - x1, y2 - y1])


# ---- fingerprint and subset -------------------------------------------------


def test_fingerprint_independent_of_folder_and_mtime(coco_root, tmp_path):
    ann = _write_coco(coco_root, _coco_doc())
    original = EvalDataset.from_coco(ann).fingerprint
    copy_root = tmp_path / "elsewhere" / "copy"
    shutil.copytree(coco_root, copy_root)
    os.utime(copy_root / "a.png", (1_000_000, 1_000_000))
    assert EvalDataset.from_coco(copy_root / "instances.json").fingerprint == original


def test_fingerprint_changes_with_boxes_names_and_files(coco_root):
    ann = _write_coco(coco_root, _coco_doc())
    base = EvalDataset.from_coco(ann).fingerprint

    doc = _coco_doc()
    doc["annotations"][1]["bbox"] = [1, 2, 3, 5]
    assert EvalDataset.from_coco(_write_coco(coco_root, doc)).fingerprint != base

    doc = _coco_doc()
    doc["categories"][0]["name"] = "kitten"
    assert EvalDataset.from_coco(_write_coco(coco_root, doc)).fingerprint != base

    doc = _coco_doc()
    doc["images"][1]["file_name"] = "c.png"
    shutil.copy(coco_root / "b.png", coco_root / "c.png")
    assert EvalDataset.from_coco(_write_coco(coco_root, doc)).fingerprint != base


def test_subset_is_deterministic_ordered_and_bounded(tmp_path):
    images = {f"images/val/{k:02d}.png": (8, 8) for k in range(20)}
    labels = {f"labels/val/{k:02d}.txt": "0 0.5 0.5 0.5 0.5\n" for k in range(20)}
    ds = EvalDataset.from_yolo(_yolo(tmp_path, images, labels))

    first = ds.subset(5, seed=3)
    again = ds.subset(5, seed=3)
    assert [i.id for i in first.images] == [i.id for i in again.images]
    ids = [i.id for i in first.images]
    assert len(ids) == 5 and ids == sorted(ids)
    assert first.class_names == ds.class_names and first.source == ds.source

    assert [i.id for i in ds.subset(5, seed=4).images] != ids
    assert len(ds.subset(20)) == 20 and len(ds.subset(99)) == 20
    with pytest.raises(ValueError):
        ds.subset(0)
    with pytest.raises(ValueError):
        ds.subset(-2)


# ---- YOLO -------------------------------------------------------------------


def test_yolo_normalised_box_to_pixels(tmp_path):
    yaml_path = _yolo(
        tmp_path,
        {"images/val/a.png": (100, 50)},
        {"labels/val/a.txt": "0 0.5 0.5 0.2 0.4\n"},
    )
    ds = EvalDataset.from_yolo(yaml_path)
    img = ds.images[0]
    assert (img.id, img.width, img.height) == (1, 100, 50)
    assert img.path == tmp_path / "images/val/a.png" and img.path.is_file()
    assert img.boxes.tolist() == [[40.0, 15.0, 60.0, 35.0]]
    assert img.class_ids.tolist() == [0] and img.class_ids.dtype == np.int64
    assert img.crowd.tolist() == [False] and img.area.tolist() == [400.0]
    assert ds.class_names == ["cat", "dog"] and ds.num_annotations == 1


def test_yolo_ids_follow_sorted_path_order(tmp_path):
    images = {"images/val/b.png": (10, 10), "images/val/a.png": (20, 20)}
    labels = {"labels/val/a.txt": "", "labels/val/b.txt": ""}
    ds = EvalDataset.from_yolo(_yolo(tmp_path, images, labels))
    assert [(i.id, i.path.name, i.width) for i in ds.images] == [
        (1, "a.png", 20),
        (2, "b.png", 10),
    ]


def test_yolo_label_uses_last_images_component(tmp_path):
    yaml_path = _yolo(
        tmp_path,
        {"images/sub/images/x.png": (10, 10)},
        {
            "images/sub/labels/x.txt": "1 0.5 0.5 1 1\n",
            # where a wrong "replace the first images component" would look
            "labels/sub/images/x.txt": "0 0.5 0.5 1 1\n",
        },
        yaml_text="names: [cat, dog]\nval: images/sub\n",
    )
    ds = EvalDataset.from_yolo(yaml_path)
    assert ds.images[0].class_ids.tolist() == [1]


def test_yolo_windows_line_endings_and_blank_lines(tmp_path):
    yaml_path = _yolo(
        tmp_path,
        {"images/val/a.png": (100, 50)},
        {"labels/val/a.txt": b"0 0.5 0.5 0.2 0.4\r\n\r\n1 0.25 0.25 0.5 0.5\r\n"},
    )
    img = EvalDataset.from_yolo(yaml_path).images[0]
    assert img.class_ids.tolist() == [0, 1]
    assert img.boxes.tolist() == [[40.0, 15.0, 60.0, 35.0], [0.0, 0.0, 50.0, 25.0]]


def test_yolo_polygon_uses_its_bounding_box(tmp_path):
    yaml_path = _yolo(
        tmp_path,
        {"images/val/a.png": (100, 50)},
        {"labels/val/a.txt": "1 0.1 0.1 0.5 0.2 0.3 0.9\n"},
    )
    img = EvalDataset.from_yolo(yaml_path).images[0]
    assert img.class_ids.tolist() == [1]
    assert img.boxes.tolist() == [[10.0, 5.0, 50.0, 45.0]]


@pytest.mark.parametrize(
    ("line", "lineno", "message"),
    [
        ("0 0.5 0.5 0.2\n", 2, "expected"),  # 4 tokens
        ("0 0.1 0.1 0.5 0.2 0.3\n", 2, "expected"),  # polygon with an odd coordinate count
        ("2 0.5 0.5 0.2 0.2\n", 2, "out of range"),
        ("-1 0.5 0.5 0.2 0.2\n", 2, "out of range"),
        ("0 nan 0.5 0.2 0.2\n", 2, "not finite"),
        ("0 0.5 inf 0.2 0.2\n", 2, "not finite"),
        ("0 0.5 0.5 -0.2 0.2\n", 2, "negative"),
        ("x 0.5 0.5 0.2 0.2\n", 2, "not an integer"),
    ],
)
def test_yolo_label_errors_name_file_and_line(tmp_path, line, lineno, message):
    yaml_path = _yolo(
        tmp_path,
        {"images/val/a.png": (100, 50)},
        {"labels/val/a.txt": "0 0.5 0.5 0.2 0.2\n" + line},
    )
    label = tmp_path / "labels/val/a.txt"
    with pytest.raises(ValueError, match=message) as info:
        EvalDataset.from_yolo(yaml_path)
    assert f"{label}:{lineno}" in str(info.value)


def test_yolo_names_as_mapping_sorted_by_key(tmp_path):
    yaml_path = _yolo(
        tmp_path,
        {"images/val/a.png": (100, 50)},
        {"labels/val/a.txt": "0 0.5 0.5 0.2 0.2\n"},
        yaml_text="names:\n  1: dog\n  0: cat\nval: images/val\n",
    )
    ds = EvalDataset.from_yolo(yaml_path)
    assert ds.class_names == ["cat", "dog"]
    assert ds.images[0].class_ids.tolist() == [0]


def test_yolo_names_mapping_with_gap_is_rejected(tmp_path):
    yaml_path = _yolo(
        tmp_path,
        {"images/val/a.png": (100, 50)},
        {"labels/val/a.txt": "0 0.5 0.5 0.2 0.2\n"},
        yaml_text="names:\n  0: cat\n  2: dog\nval: images/val\n",
    )
    with pytest.raises(ValueError, match="no gaps"):
        EvalDataset.from_yolo(yaml_path)


def test_yolo_no_label_files_anywhere_is_an_error(tmp_path):
    yaml_path = _yolo(tmp_path, {"images/val/a.png": (10, 10)})
    with pytest.raises(ValueError, match="no label files") as info:
        EvalDataset.from_yolo(yaml_path)
    assert str(tmp_path / "labels/val/a.txt") in str(info.value)


def test_yolo_missing_and_empty_labels_mean_no_objects(tmp_path):
    images = {"images/val/a.png": (10, 10), "images/val/b.png": (10, 10)}
    yaml_path = _yolo(
        tmp_path, images, {"labels/val/a.txt": "", "labels/val/c.txt": "0 0.5 0.5 1 1\n"}
    )
    ds = EvalDataset.from_yolo(yaml_path)
    assert len(ds) == 2
    assert ds.images[0].boxes.shape == (0, 4) and ds.images[1].boxes.shape == (0, 4)
    assert ds.num_annotations == 0


def test_yolo_dataset_directory_needs_exactly_one_yaml(tmp_path):
    _yolo(tmp_path, {"images/val/a.png": (10, 10)}, {"labels/val/a.txt": "0 .5 .5 1 1\n"})
    (tmp_path / "dataset.yaml").write_text(YAML, encoding="utf-8")
    with pytest.raises(ValueError, match="found 2"):
        EvalDataset.from_yolo(tmp_path)
    (tmp_path / "data.yaml").unlink()
    (tmp_path / "dataset.yaml").unlink()
    with pytest.raises(ValueError, match="found 0"):
        EvalDataset.from_yolo(tmp_path)


def test_yolo_directory_with_single_yaml_loads(tmp_path):
    _yolo(tmp_path, {"images/val/a.png": (10, 10)}, {"labels/val/a.txt": "1 .5 .5 1 1\n"})
    ds = EvalDataset.from_yolo(tmp_path)
    assert ds.images[0].class_ids.tolist() == [1]
    assert ds.source == str(tmp_path)


def test_yolo_path_key_relative_to_yaml_and_entries_relative_to_path(tmp_path):
    root = tmp_path / "ds"
    yaml_path = _yolo(
        root / "data_root",
        {"images/val/a.png": (10, 10)},
        {"labels/val/a.txt": "0 .5 .5 1 1\n"},
    )
    yaml_path = root / "data.yaml"
    yaml_path.write_text("path: data_root\nnames: [cat]\nval: images/val\n", encoding="utf-8")
    ds = EvalDataset.from_yolo(yaml_path)
    assert ds.images[0].path == root / "data_root/images/val/a.png"


def test_yolo_txt_list_and_list_of_entries_dedupe(tmp_path):
    images = {"images/val/a.png": (10, 10), "images/val/b.png": (10, 10)}
    labels = {"labels/val/a.txt": "0 .5 .5 1 1\n", "labels/val/b.txt": ""}
    listing = "images/val/a.png\n\nimages/val/b.png\n"
    _yolo(
        tmp_path,
        images,
        {**labels, "list.txt": listing},
        yaml_text="names: [cat, dog]\nval: [images/val, list.txt]\n",
    )
    ds = EvalDataset.from_yolo(tmp_path / "data.yaml")
    assert [i.path.name for i in ds.images] == ["a.png", "b.png"]


def test_yolo_missing_listed_image_reports_count(tmp_path):
    _yolo(
        tmp_path,
        {"images/val/a.png": (10, 10)},
        {"labels/val/a.txt": "0 .5 .5 1 1\n"},
        yaml_text="names: [cat]\nval: list.txt\n",
    )
    (tmp_path / "list.txt").write_text("images/val/a.png\nimages/val/gone.png\n")
    with pytest.raises(FileNotFoundError, match=r"1 image files listed under 'val'") as info:
        EvalDataset.from_yolo(tmp_path / "data.yaml")
    assert "gone.png" in str(info.value)


def test_yolo_missing_split_key_lists_available(tmp_path):
    yaml_path = _yolo(tmp_path, {"images/val/a.png": (10, 10)}, {"labels/val/a.txt": ""})
    with pytest.raises(ValueError, match="no 'test' key"):
        EvalDataset.from_yolo(yaml_path, split="test")


def test_yolo_download_key_is_never_run(tmp_path):
    marker = tmp_path / "ran"
    yaml_path = _yolo(
        tmp_path,
        {"images/val/a.png": (10, 10)},
        {"labels/val/a.txt": "0 .5 .5 1 1\n"},
        yaml_text=f"names: [cat]\nval: images/val\ndownload: touch {marker}\n",
    )
    EvalDataset.from_yolo(yaml_path)
    assert not marker.exists()


# ---- dispatch ---------------------------------------------------------------


def test_load_dataset_dispatch(coco_root, tmp_path):
    ann = _write_coco(coco_root, _coco_doc())
    ds = load_dataset(ann)
    assert load_dataset(ds) is ds
    assert load_dataset(str(ann)).fingerprint == ds.fingerprint
    assert load_dataset(ann, images_dir=coco_root).fingerprint == ds.fingerprint

    yolo = _yolo(
        tmp_path / "yolo",
        {"images/val/a.png": (10, 10)},
        {"labels/val/a.txt": "0 .5 .5 1 1\n"},
        yaml_text="names: [cat]\nval: images/val\n",
    )
    assert load_dataset(yolo).num_annotations == 1
    assert load_dataset(yolo.parent).num_annotations == 1
    with pytest.raises(ValueError, match="unsupported"):
        load_dataset(tmp_path / "notes.txt")


def test_dataset_import_does_not_import_torch(coco_root, tmp_path):
    ann = _write_coco(coco_root, _coco_doc())
    yolo = _yolo(
        tmp_path / "yolo",
        {"images/val/a.png": (10, 10)},
        {"labels/val/a.txt": "0 .5 .5 1 1\n"},
        yaml_text="names: [cat]\nval: images/val\n",
    )
    code = (
        "import sys\n"
        "from odii.eval.dataset import load_dataset\n"
        "load_dataset(sys.argv[1]); load_dataset(sys.argv[2])\n"
        "sys.exit(int('torch' in sys.modules))\n"
    )
    result = subprocess.run([sys.executable, "-c", code, str(ann), str(yolo.parent)], check=False)
    assert result.returncode == 0


def test_images_and_arrays_have_contract_types(coco_root):
    ds = EvalDataset.from_coco(_write_coco(coco_root, _coco_doc()))
    img = ds.images[0]
    assert isinstance(img.width, int) and isinstance(img.id, int)
    assert img.boxes.dtype == np.float64 and img.boxes.shape == (1, 4)
    assert img.class_ids.dtype == np.int64 and img.crowd.dtype == bool
    assert img.area.dtype == np.float64


def test_images_dir_is_rejected_for_yolo(tmp_path):
    (tmp_path / "data.yaml").write_text("names: [a]\nval: images\n")
    for data in (tmp_path, tmp_path / "data.yaml"):
        with pytest.raises(ValueError, match="images_dir"):
            load_dataset(data, images_dir=tmp_path)


def test_repeated_class_names_are_rejected():
    with pytest.raises(ValueError, match="repeated class names"):
        EvalDataset(images=[], class_names=["cat", "dog", "cat"], source="x")
