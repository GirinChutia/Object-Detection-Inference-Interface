"""Shared setup for the example notebooks: find weights and images, show pictures."""

import os
import warnings
from pathlib import Path

import cv2
from IPython.display import Image, display

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "tests" / "images"
WEIGHTS = Path(os.environ.get("ODII_WEIGHTS_DIR", ROOT / "weights")).expanduser()

# Harmless messages from the bundled YOLOv6 and YOLOv7 code.
warnings.filterwarnings("ignore", message="torch.meshgrid")
warnings.filterwarnings("ignore", message="The .grad attribute")


def weights(filename):
    """Return the path to a weights file, or say where to put it."""
    path = WEIGHTS / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"{filename} not found. Download it into ./weights, or set ODII_WEIGHTS_DIR "
            "to the folder that holds it."
        )
    return path


def show(image, width=640):
    """Display a BGR image in the notebook, shrunk to ``width`` to keep saved outputs small."""
    if image.shape[1] > width:
        image = cv2.resize(image, None, fx=width / image.shape[1], fy=width / image.shape[1],
                           interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Could not encode the image")
    display(Image(data=data.tobytes(), format="jpeg", width=image.shape[1]))


def outline(image, dets, thickness=2):
    """Return a copy with boxes only, for scenes too crowded for labels."""
    out = image.copy()
    for x1, y1, x2, y2 in dets.xyxy.astype(int).tolist():
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), thickness)
    return out
