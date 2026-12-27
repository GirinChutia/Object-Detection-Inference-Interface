"""Single-file HTML report for :class:`~odii.eval.diff.DiffReport` (torch-free).

Everything (CSS, script, charts, images) is inlined so the file opens offline and can
be attached to a ticket or PR.
"""

from __future__ import annotations

import base64
import html
import os
from pathlib import Path
from typing import Any

import numpy as np

from .._kernels import box_match
from ..pipeline import read_image
from .diff import shared_class_ids

_GALLERY_WIDTH = 640
_SIZE_BANDS = (("small (< 32²)", 0.0, 32.0**2), ("medium (32² - 96²)", 32.0**2, 96.0**2),
               ("large (≥ 96²)", 96.0**2, float("inf")))
# BGR
_MATCHED = (150, 150, 150)
_ONLY_BASE = (40, 40, 220)
_ONLY_CAND = (0, 140, 255)

_CSS = """
:root{--bg:#fff;--fg:#1a1c1f;--muted:#646b73;--line:#dfe3e8;--card:#f6f7f9;
--a:#3b6fd4;--b:#e07b00;--c:#2e9e6b;--bad:#c62828}
@media (prefers-color-scheme:dark){:root{--bg:#15171a;--fg:#e8eaed;--muted:#9aa2ab;
--line:#2e3238;--card:#1d2024;--a:#6c98ee;--b:#f59f3a;--c:#4cc38d;--bad:#ff6b6b}}
*{box-sizing:border-box}
body{font:14px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--fg);
margin:0 auto;padding:24px;max-width:1340px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:32px 0 10px}
.muted{color:var(--muted)}
.kpis{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.kpi b{display:block;font-size:20px;font-variant-numeric:tabular-nums}
.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:8px}
figure{margin:0}img{width:100%;height:auto;border-radius:6px;display:block}
.case{border-top:1px solid var(--line);padding:12px 0}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--line);padding:5px 8px;text-align:right}
th:first-child,td:first-child{text-align:left}
th{cursor:pointer;user-select:none;white-space:nowrap}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 12px}
svg text{fill:var(--muted);font-size:11px}
.stack{display:flex;height:18px;border-radius:4px;overflow:hidden;background:var(--card)}
"""

_JS = """
document.querySelectorAll('th').forEach((th,i)=>th.addEventListener('click',()=>{
  const body=th.closest('table').tBodies[0],dir=th.dataset.dir==='1'?-1:1;
  th.dataset.dir=dir;
  const key=tr=>{const t=tr.cells[th.cellIndex].dataset.v??tr.cells[th.cellIndex].textContent;
    return isNaN(t)?t:Number(t)};
  [...body.rows].sort((a,b)=>key(a)>key(b)?dir:key(a)<key(b)?-dir:0)
    .forEach(r=>body.appendChild(r));
}));
const only=document.getElementById('onlyDiff');
only.addEventListener('change',()=>document.querySelectorAll('tr[data-diff="0"]')
  .forEach(r=>r.hidden=only.checked));
"""


def _e(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _severity(item) -> tuple[float, float, float]:
    return (
        item.only_baseline + item.only_candidate,
        1.0 - item.mean_iou,
        abs(item.mean_score_delta),
    )


def _load_bgr8(image: Any) -> np.ndarray | None:
    """Best-effort 8-bit BGR copy of the diff input for display."""
    try:
        arr = np.asarray(read_image(image, preserve_depth=True))
    except (OSError, ValueError, TypeError):
        return None
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        lo, hi = np.nanpercentile(arr, (1, 99))
        arr = np.clip((arr - lo) / max(float(hi - lo), 1e-6) * 255.0, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    return arr[:, :, :3]


def _draw(img: np.ndarray, dets, unmatched: set[int], colour) -> str:
    """Render boxes on a downscaled copy and return it as a JPEG data URI."""
    import cv2

    scale = min(1.0, _GALLERY_WIDTH / img.shape[1])
    out = cv2.resize(img, None, fx=scale, fy=scale) if scale < 1.0 else img.copy()
    # matched boxes first so differences are drawn on top
    for i in sorted(range(len(dets)), key=lambda k: k in unmatched):
        x1, y1, x2, y2 = (round(float(v) * scale) for v in dets.xyxy[i])
        col = colour if i in unmatched else _MATCHED
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2 if i in unmatched else 1)
        label = f"{dets._name(int(dets.class_ids[i]))} {float(dets.scores[i]):.2f}"
        cv2.putText(out, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1,
                    cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _match(item, iou_match: float):
    a, b = item.baseline, item.candidate
    a_ids, b_ids = shared_class_ids(a, b)
    return box_match(a.xyxy, a_ids, b.xyxy, b_ids, iou_threshold=iou_match)


def _gallery(report, max_gallery: int) -> str:
    worst = sorted(
        (im for im in report.images if im.baseline is not None and max(_severity(im)) > 1e-3),
        key=_severity,
        reverse=True,
    )[:max_gallery]
    if not worst:
        return "<p class=muted>No images differ.</p>"
    out = [
        ("<p class=muted><span class=sw style='background:#999'></span>matched"
        "<span class=sw style='background:#dc2828'></span>baseline only (missed)"
        "<span class=sw style='background:#ff8c00'></span>candidate only (new)</p>")
    ]
    for item in worst:
        out.append(
            f"<div class=case><div><b>{_e(item.source)}</b> <span class=muted>"
            f"missed {item.only_baseline} · new {item.only_candidate} · IoU {item.mean_iou:.3f}"
            f" · score Δ {item.mean_score_delta:+.3f}</span></div>"
        )
        img = _load_bgr8(item.image)
        if img is None:
            out.append("<p class=muted>Image could not be loaded.</p></div>")
            continue
        _, only_base, only_cand = _match(item, report.iou_match)
        left = _draw(img, item.baseline, set(only_base), _ONLY_BASE)
        right = _draw(img, item.candidate, set(only_cand), _ONLY_CAND)
        out.append(
            f"<div class=pair><figure><img src='{left}' alt='baseline'>"
            f"<figcaption class=muted>baseline</figcaption></figure>"
            f"<figure><img src='{right}' alt='candidate'>"
            f"<figcaption class=muted>candidate</figcaption></figure></div></div>"
        )
    return "".join(out)


def _histogram(report) -> str:
    def scores(attr: str) -> np.ndarray:
        parts = [getattr(im, attr).scores for im in report.images if getattr(im, attr) is not None]
        return np.concatenate(parts) if parts else np.zeros(0)

    bins = np.linspace(0.0, 1.0, 21)
    a = np.histogram(scores("baseline"), bins=bins)[0]
    b = np.histogram(scores("candidate"), bins=bins)[0]
    top = max(int(a.max(initial=0)), int(b.max(initial=0)), 1)
    bars = []
    for i in range(len(a)):
        x = 30 + i * 32
        for offset, count, var, name in ((2, a[i], "--a", "baseline"), (16, b[i], "--b", "candidate")):
            h = 120.0 * int(count) / top
            bars.append(
                f"<rect x='{x + offset}' y='{130 - h:.1f}' width='13' height='{h:.1f}' "
                f"style='fill:var({var})'><title>{name} {bins[i]:.2f}-{bins[i + 1]:.2f}: "
                f"{int(count)}</title></rect>"
            )
    ticks = "".join(f"<text x='{30 + i * 160}' y='146'>{i / 4:.2f}</text>" for i in range(5))
    return (
        "<p class=muted><span class=sw style='background:var(--a)'></span>baseline"
        "<span class=sw style='background:var(--b)'></span>candidate</p>"
        f"<div class=scroll><svg viewBox='0 0 690 150' width='100%' role='img' "
        f"aria-label='confidence histogram'><text x='0' y='14'>{top}</text>"
        f"<text x='0' y='130'>0</text>{''.join(bars)}{ticks}</svg></div>"
    )


def _size_table(report) -> str:
    counts = {name: [0, 0, 0] for name, _, _ in _SIZE_BANDS}  # matched, missed, new

    def add(box: np.ndarray, column: int) -> None:
        area = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
        for name, lo, hi in _SIZE_BANDS:
            if lo <= area < hi:
                counts[name][column] += 1
                return

    for item in report.images:
        if item.baseline is None:
            continue
        matched, only_base, only_cand = _match(item, report.iou_match)
        for i, _, _ in matched:
            add(item.baseline.xyxy[i], 0)
        for i in only_base:
            add(item.baseline.xyxy[i], 1)
        for j in only_cand:
            add(item.candidate.xyxy[j], 2)
    rows = "".join(
        f"<tr><td>{_e(name)}</td><td>{m}</td><td>{miss}</td><td>{new}</td>"
        f"<td>{(miss / (m + miss)) if m + miss else 0.0:.1%}</td></tr>"
        for name, (m, miss, new) in counts.items()
    )
    return (
        "<div class=scroll><table><thead><tr><th>box area (original px)</th><th>matched</th>"
        f"<th>missed</th><th>new</th><th>miss rate</th></tr></thead><tbody>{rows}</tbody></table>"
        "</div>"
    )


def _stages(report) -> str:
    if not report.stage_ms:
        return (
            "<p class=muted>Not collected. Use <code>odii.diff(..., stages=True)</code> "
            "with Pipeline detectors.</p>"
        )
    longest = max(sum(v.values()) for v in report.stage_ms.values()) or 1.0
    out = [
        ("<p class=muted><span class=sw style='background:var(--a)'></span>pre"
        "<span class=sw style='background:var(--b)'></span>model"
        "<span class=sw style='background:var(--c)'></span>post (median ms)</p>")
    ]
    for label, stages in report.stage_ms.items():
        segments = "".join(
            f"<div title='{k} {stages[k]:.2f} ms' style='width:{100 * stages[k] / longest:.2f}%;"
            f"background:var({var})'></div>"
            for k, var in (("pre", "--a"), ("model", "--b"), ("post", "--c"))
        )
        detail = " · ".join(f"{k} {v:.2f}" for k, v in stages.items())
        out.append(f"<div>{_e(label)} <span class=muted>{detail}</span></div>"
                   f"<div class=stack>{segments}</div>")
    return "".join(out)


def _image_table(report) -> str:
    rows = []
    for im in report.images:
        differs = int(bool(im.only_baseline or im.only_candidate))
        rows.append(
            f"<tr data-diff='{differs}'><td>{_e(im.source)}</td><td>{im.matched}</td>"
            f"<td>{im.only_baseline}</td><td>{im.only_candidate}</td><td>{im.mean_iou:.3f}</td>"
            f"<td>{im.mean_score_delta:+.3f}</td><td>{im.baseline_ms:.1f}</td>"
            f"<td>{im.candidate_ms:.1f}</td></tr>"
        )
    heads = ("image", "matched", "missed", "new", "IoU", "score Δ", "baseline ms", "candidate ms")
    return (
        "<label><input type=checkbox id=onlyDiff> only images with missed or new boxes</label>"
        "<div class=scroll><table><thead><tr>"
        + "".join(f"<th>{h}</th>" for h in heads)
        + f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def render_html(report, max_gallery: int = 12) -> str:
    s = report.summary()
    kpis = (
        ("images", s["num_images"]),
        ("matched", s["total_matched"]),
        ("missed", s["total_only_baseline"]),
        ("new", s["total_only_candidate"]),
        ("miss rate", f"{s['miss_rate']:.2%}"),
        ("mean IoU", f"{s['mean_iou']:.4f}"),
        ("score Δ", f"{s['mean_score_delta']:+.4f}"),
        ("baseline ms", f"{s['mean_baseline_ms']:.1f}"),
        ("candidate ms", f"{s['mean_candidate_ms']:.1f}"),
    )
    cards = "".join(f"<div class=kpi><span class=muted>{k}</span><b>{v}</b></div>" for k, v in kpis)
    return (
        "<!DOCTYPE html>\n<html lang=en><head><meta charset=utf-8>"
        "<meta name=viewport content='width=device-width,initial-scale=1'>"
        f"<title>ODII diff report</title><style>{_CSS}</style></head><body>"
        "<h1>ODII diff report</h1>"
        f"<div class=muted>candidate compared with baseline, match IoU ≥ {report.iou_match:g}</div>"
        f"<h2>Summary</h2><div class=kpis>{cards}</div>"
        f"<h2>Worst disagreements</h2>{_gallery(report, max_gallery)}"
        f"<h2>Confidence distribution</h2>{_histogram(report)}"
        f"<h2>By box size</h2>{_size_table(report)}"
        f"<h2>Stage latency</h2>{_stages(report)}"
        f"<h2>All images</h2>{_image_table(report)}"
        f"<script>{_JS}</script></body></html>\n"
    )


def write_html(report, path: str | os.PathLike, max_gallery: int = 12) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(report, max_gallery=max_gallery), encoding="utf-8")


__all__ = ["render_html", "write_html"]
