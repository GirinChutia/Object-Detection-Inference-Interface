#!/usr/bin/env python3
"""Suite 4: TTA benchmark CLI (batched tensor flips vs naive OpenCV image-loop TTA)."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

import odii
from odii._kernels import wbf
from odii.pipeline import read_image


def _parse_str_list(raw: str) -> list[str]:
    vals = [x.strip() for x in raw.split(",") if x.strip()]
    return vals


def _parse_float_list(raw: str) -> list[float]:
    vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals or any(v <= 0.0 for v in vals):
        raise argparse.ArgumentTypeError(f"Expected positive comma-separated floats, got {raw!r}")
    return vals


def _sync_device(device) -> None:
    if device is None:
        return
    dev_type = getattr(device, "type", str(device)).split(":")[0]
    torch = sys.modules.get("torch")
    if torch is None:
        return
    if dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif dev_type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def _collect_env(device_label: str) -> dict[str, str]:
    torch = sys.modules.get("torch")
    torch_ver = getattr(torch, "__version__", "not loaded")
    return {
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "torch": str(torch_ver),
        "opencv": cv2.__version__,
        "device": device_label,
    }


def _print_env(env: dict[str, str]) -> None:
    print("## Environment")
    for k, v in env.items():
        print(f"- **{k}:** {v}")
    print()


def _print_markdown_table(rows: list[dict]) -> None:
    print("| method | views | p50 (ms) | p95 (ms) | mean (ms) | overhead vs 1-pass | FPS |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        print(
            f"| {r['method']} | {r['views']} | "
            f"{r['p50_ms']:.2f} | {r['p95_ms']:.2f} | "
            f"{r['mean_ms']:.2f} | {r['overhead_vs_single']:.2f}x | {r['fps']:.2f} |"
        )


def _bench_fn(
    fn: Callable[[], object],
    device,
    warmup: int,
    runs: int,
) -> tuple[float, float, float]:
    for _ in range(warmup):
        fn()
        _sync_device(device)
    times_ms = np.empty(runs, dtype=np.float64)
    for i in range(runs):
        _sync_device(device)
        t0 = time.perf_counter()
        fn()
        _sync_device(device)
        times_ms[i] = (time.perf_counter() - t0) * 1000.0
    return (
        float(np.percentile(times_ms, 50)),
        float(np.percentile(times_ms, 95)),
        float(times_ms.mean()),
    )


def _naive_tta_call(det, img: np.ndarray, flips: tuple[str, ...], scales: tuple[float, ...]):
    h, w = img.shape[:2]
    norm = np.array([w, h, w, h], dtype=np.float32)
    boxes_list: list[np.ndarray] = []
    scores_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []

    for s in scales:
        if abs(s - 1.0) > 1e-6:
            scaled = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))))
        else:
            scaled = img
        sh, sw = scaled.shape[:2]

        views: list[tuple[np.ndarray, str | None]] = [(scaled, None)]
        for f in flips:
            if f == "h":
                views.append((cv2.flip(scaled, 1), "h"))
            elif f == "v":
                views.append((cv2.flip(scaled, 0), "v"))

        for view_img, flip_mode in views:
            inner_conf = min(float(det.conf), 0.1)
            d = det(view_img, conf=inner_conf)
            if len(d) == 0:
                boxes_list.append(np.empty((0, 4), dtype=np.float32))
                scores_list.append(np.empty((0,), dtype=np.float32))
                labels_list.append(np.empty((0,), dtype=np.int64))
                continue
            xyxy = d.xyxy.astype(np.float32, copy=True)
            if flip_mode == "h":
                x1 = sw - xyxy[:, 2]
                x2 = sw - xyxy[:, 0]
                xyxy[:, 0], xyxy[:, 2] = x1, x2
            elif flip_mode == "v":
                y1 = sh - xyxy[:, 3]
                y2 = sh - xyxy[:, 1]
                xyxy[:, 1], xyxy[:, 3] = y1, y2
            if abs(s - 1.0) > 1e-6:
                xyxy[:, [0, 2]] *= w / float(sw)
                xyxy[:, [1, 3]] *= h / float(sh)
            boxes_list.append(np.clip(xyxy / norm, 0.0, 1.0))
            scores_list.append(d.scores.astype(np.float32, copy=False))
            labels_list.append(d.class_ids.astype(np.int64, copy=False))

    boxes, scores, labels, _ = wbf(
        boxes_list,
        scores_list,
        labels_list,
        iou_threshold=float(det.iou),
        skip_box_thr=0.0,
        conf_type="avg",
    )
    keep = scores >= float(det.conf)
    return boxes[keep], scores[keep], labels[keep]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Suite 4: Benchmark ODII batched tensor TTA vs naive image-loop TTA."
    )
    p.add_argument("--model", required=True, help="Registered ODII model name (e.g. yolov7).")
    p.add_argument("--weights", default=None, help="Path to model weights file.")
    p.add_argument("--trust", action="store_true",
                   help="allow pickled checkpoints (YOLOv6/YOLOv7), which can run code; only for files you trust")
    p.add_argument(
        "--image",
        default="tests/images/test_image.jpg",
        help="Path to input image (default: tests/images/test_image.jpg).",
    )
    p.add_argument("--device", default="auto", help="Device string (auto, cpu, cuda, mps).")
    p.add_argument(
        "--flips",
        type=_parse_str_list,
        default=["h"],
        help="Comma-separated flip modes from {h,v} (default: h).",
    )
    p.add_argument(
        "--scales",
        type=_parse_float_list,
        default=[1.0],
        help="Comma-separated scale factors (default: 1.0).",
    )
    p.add_argument(
        "--merge",
        default="wbf",
        choices=("wbf", "nms", "soft_nms", "diou_nms"),
        help="Fusion method for odii.tta (default: wbf).",
    )
    p.add_argument("--runs", type=int, default=20, help="Timed runs per method (default: 20).")
    p.add_argument("--warmup", type=int, default=3, help="Warmup iterations per method (default: 3).")
    p.add_argument("--cooldown", type=float, default=1.0, help="Seconds to sleep between methods (default: 1).")
    p.add_argument("--out", default=None, help="Optional path to write JSON results.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.runs < 1:
        raise ValueError(f"--runs must be >= 1, got {args.runs}")
    if args.warmup < 0:
        raise ValueError(f"--warmup must be >= 0, got {args.warmup}")
    if args.cooldown < 0:
        raise ValueError(f"--cooldown must be >= 0, got {args.cooldown}")

    flips = tuple(args.flips)
    scales = tuple(args.scales)
    n_views = len(scales) * (1 + len(flips))

    img = read_image(args.image)
    det = odii.load(args.model, weights=args.weights, device=args.device,
                    **({"trust": True} if args.trust else {}))
    loaded_device = str(det.device) if det.device is not None else "none"
    env = _collect_env(loaded_device)
    _print_env(env)

    tta_det = odii.tta(det, flips=flips, scales=scales, merge=args.merge)

    methods: list[tuple[str, int, Callable[[], object]]] = [
        ("single-pass baseline", 1, lambda: det(img)),
        ("odii.tta (batched tensor)", n_views, lambda: tta_det(img)),
        ("naive image-loop TTA (OpenCV)", n_views, lambda: _naive_tta_call(det, img, flips, scales)),
    ]

    results: list[dict] = []
    baseline_mean_ms: float | None = None

    for idx, (name, views, fn) in enumerate(methods):
        p50, p95, mean = _bench_fn(fn, det.device, warmup=args.warmup, runs=args.runs)
        if baseline_mean_ms is None:
            baseline_mean_ms = mean
        overhead = (mean / baseline_mean_ms) if baseline_mean_ms > 0 else 0.0
        fps = (1000.0 / mean) if mean > 0 else 0.0
        results.append(
            {
                "method": name,
                "model": args.model,
                "views": views,
                "flips": list(flips),
                "scales": list(scales),
                "merge": args.merge,
                "runs": args.runs,
                "warmup": args.warmup,
                "p50_ms": round(p50, 4),
                "p95_ms": round(p95, 4),
                "mean_ms": round(mean, 4),
                "overhead_vs_single": round(overhead, 4),
                "fps": round(fps, 4),
            }
        )
        if args.cooldown > 0 and idx < len(methods) - 1:
            time.sleep(args.cooldown)

    _print_markdown_table(results)

    if args.out is not None:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "env": env,
            "config": {
                "model": args.model,
                "weights": args.weights,
                "image": args.image,
                "device": loaded_device,
                "flips": list(flips),
                "scales": list(scales),
                "merge": args.merge,
                "runs": args.runs,
                "warmup": args.warmup,
                "cooldown": args.cooldown,
            },
            "results": results,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
