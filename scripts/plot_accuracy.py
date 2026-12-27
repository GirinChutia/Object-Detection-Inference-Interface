"""Draw assets/accuracy.svg and its light version: AP of every built-in model, by family.

    python scripts/plot_accuracy.py

AP comes from the table in docs/models.md. The parameter counts are of the networks as ODII
runs them: ``sum(p.numel() for p in odii.load(...).model.module.parameters())``.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# family: (colour, [(ODII name, version, millions of parameters)])
FAMILIES = {
    "RF-DETR": ("rfdetr", [
        ("rfdetr-l", "Large", 33.93), ("rfdetr-m", "Medium", 33.69),
        ("rfdetr-s", "Small", 32.11), ("rfdetr-n", "Nano", 30.47)]),
    "D-FINE": ("dfine", [
        ("dfine-x", "Extra large", 62.62), ("dfine-l", "Large", 31.24),
        ("dfine-m", "Medium", 19.56), ("dfine-s", "Small", 10.31), ("dfine-n", "Nano", 3.77)]),
    "YOLOv9": ("yolo", [
        ("yolov9-c", "Compact", 25.50), ("yolov9-m", "Medium", 20.12),
        ("yolov9-s", "Small", 7.23), ("yolov9-t", "Tiny", 2.04)]),
    "YOLOX": ("yolo", [
        ("yolox-x", "Extra large", 99.07), ("yolox-l", "Large", 54.21),
        ("yolox-m", "Medium", 25.33), ("yolox-s", "Small", 8.97)]),
    "Faster R-CNN": ("fasterrcnn", [
        ("fasterrcnn-r50v2", "ResNet-50 v2", 43.71), ("fasterrcnn-mobilenet", "MobileNet", 19.41),
        ("fasterrcnn-r50", "ResNet-50", 41.81),
        ("fasterrcnn-mobilenet-320", "MobileNet 320", 19.41)]),
    # these come in one size
    "YOLOv7": ("yolo", [("yolov7", "", 37.62)]),
    "YOLOv4": ("yolo", [("yolov4", "", 64.36)]),
    "YOLOv3": ("yolo", [("yolov3", "", 61.95)]),
}
THEMES = {
    "accuracy.svg": {
        "surface": "#0f2a22", "border": "#2a5044", "grid": "#1f4337", "axis": "#70897e",
        "ink": "#ecf6f0", "text": "#c3d8cd", "muted": "#a2c0b2",
        "rfdetr": "#338ced", "dfine": "#00a888", "fasterrcnn": "#e76624", "yolo": "#8fa69b"},
    "accuracy-light.svg": {
        "surface": "#f6f9f7", "border": "#d2ded6", "grid": "#e1e9e4", "axis": "#8aa195",
        "ink": "#0f2a22", "text": "#3b5549", "muted": "#587063",
        "rfdetr": "#257de0", "dfine": "#009c80", "fasterrcnn": "#d9591a", "yolo": "#7f958a"},
}
WIDTH, LEFT, RIGHT = 900, 36, 864
WORDS, NAMES, ZERO, FULL = 160, 268, 452, 752  # column starts; FULL is 80 AP
TOP, ROW, GAP = 118, 21, 17
SANS = "-apple-system, BlinkMacSystemFont, 'IBM Plex Sans', 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"


def read_ap():
    table = (ROOT / "docs/models.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| `([\w-]+)` \| ([\d.]+) \|", table, re.MULTILINE)
    ap = {name: float(value) for name, value in rows}
    drawn = {name for _, models in FAMILIES.values() for name, *_ in models}
    if ap.keys() != drawn:
        raise SystemExit(f"docs/models.md and FAMILIES differ: {sorted(ap.keys() ^ drawn)}")
    return ap


def draw(ap, c):
    def text(x, y, value, size=13, fill="text", anchor="start", weight=400, font=None):
        family = f' font-family="{font}"' if font else ""
        return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{c[fill]}" '
                f'text-anchor="{anchor}" font-weight="{weight}"{family}>{value}</text>')

    def line(x1, y1, x2, y2, stroke):
        return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                f'stroke="{c[stroke]}" stroke-width="1"/>')

    count = len(ap)
    sizes = [len(models) for _, models in FAMILIES.values()]
    # families of one model follow each other without a divider
    divided = [i > 0 and max(sizes[i - 1:i + 1]) > 1 for i in range(len(sizes))]
    bottom = TOP + count * ROW + sum(divided) * GAP
    height = bottom + 48
    scale = (FULL - ZERO) / 80
    rows, grid = [], []
    y = TOP
    for divide, (family, (colour, models)) in zip(divided, FAMILIES.items()):
        if divide:
            rows.append(line(LEFT, y + GAP / 2, RIGHT, y + GAP / 2, "border"))
            y += GAP
        rows.append(text(LEFT, y + 15, family, 14, "ink", weight=700))
        for name, words, params in models:
            end = ZERO + ap[name] * scale
            rows += [
                text(WORDS, y + 15, words),
                text(NAMES, y + 15, name, 11.5, "muted", font=MONO),
                (f'<path d="M{ZERO} {y + 4}H{end - 3:.1f}q3 0 3 3V{y + 14}q0 3 -3 3H{ZERO}Z" '
                 f'fill="{c[colour]}"/>'),
                text(end + 8, y + 15, f"{ap[name]:.1f}", 13, "ink", weight=600),
                text(RIGHT, y + 15, f"{params:.0f} M", 12.5, "muted", "end"),
            ]
            y += ROW
    for value in (0, 20, 40, 60, 80):
        x = ZERO + value * scale
        grid += [line(x, TOP - 2, x, bottom + 4, "axis" if value == 0 else "grid"),
                 text(x, bottom + 22, value, 11.5, "muted", "middle")]
    scores = "; ".join(f"{name} {ap[name]}" for name in sorted(ap, key=ap.get, reverse=True))
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
        f'viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="t d" font-family="{SANS}">'
    )
    card = (
        f'<rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{height - 1}" rx="10" '
        f'fill="{c["surface"]}" stroke="{c["border"]}"/>'
    )
    out = [
        svg,
        f'<title id="t">Accuracy of the {count} built-in models on Pascal VOC</title>',
        f'<desc id="d">AP on Pascal VOC 2007 test: {scores}.</desc>',
        card,
        text(LEFT, 42, f"Accuracy of the {count} built-in models", 19, "ink", weight=700),
        text(LEFT, 65, "Average precision (AP) from 0 to 100 on the VOC2007 test set. Higher is better.", 12.5, "muted"),
        text(LEFT, 102, "Family", 12, "muted", weight=600),
        text(WORDS, 102, "Version", 12, "muted", weight=600),
        text(NAMES, 102, "Name in ODII", 12, "muted", weight=600),
        text(ZERO, 102, "AP", 12, "muted", weight=600),
        text(RIGHT, 102, "Parameters", 12, "muted", "end", 600),
    ]
    return "\n".join(out + grid + rows) + "\n</svg>\n"


def main():
    ap = read_ap()
    for name, theme in THEMES.items():
        (ROOT / "assets" / name).write_text(draw(ap, theme), encoding="utf-8")


if __name__ == "__main__":
    main()
