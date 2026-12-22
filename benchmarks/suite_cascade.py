#!/usr/bin/env python3
"""Suite 5: Failure-aware cascade benchmark CLI (cascade vs always-tiled vs single-pass)."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import odii
from odii.pipeline import read_image
from odii.post import QualityGate
from odii.pre import InputQualityGate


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
    print("| mode | frames | p50 (ms/frame) | p95 (ms/frame) | mean (ms/frame) | effective FPS | bad intercepted |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        bi = f"{r['bad_intercept_rate'] * 100.0:.1f}%" if r["bad_intercept_rate"] is not None else "n/a"
        print(
            f"| {r['mode']} | {r['frames']} | "
            f"{r['p50_ms_per_frame']:.2f} | {r['p95_ms_per_frame']:.2f} | "
            f"{r['mean_ms_per_frame']:.2f} | {r['effective_fps']:.2f} | {bi} |"
        )


def _build_mixed_stream(base_img: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Build a synthetic 10-frame mixed stream of bad, clear, and gray-zone frames.

    Composition:
    - 2 bad frames (1 black/dark frame, 1 heavily blurred frame)
    - 5 clear frames (base image)
    - 3 gray-zone frames (reduced contrast / mild Gaussian blur)
    """
    dark = np.zeros_like(base_img)
    heavy_blur = cv2.GaussianBlur(base_img, (51, 51), 15.0)
    gray_zone = cv2.convertScaleAbs(
        cv2.GaussianBlur(base_img, (7, 7), 1.8),
        alpha=0.65,
        beta=40.0,
    )
    return [
        ("bad_dark", dark),
        ("clear", base_img),
        ("clear", base_img),
        ("gray_zone", gray_zone),
        ("clear", base_img),
        ("bad_blur", heavy_blur),
        ("gray_zone", gray_zone),
        ("clear", base_img),
        ("gray_zone", gray_zone),
        ("clear", base_img),
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Suite 5: Benchmark failure-aware cascade vs always-tiled vs single-pass."
    )
    p.add_argument("--model", required=True, help="Registered ODII model name (e.g. yolov7).")
    p.add_argument("--weights", default=None, help="Path to model weights file.")
    p.add_argument("--trust", action="store_true",
                   help="allow pickled checkpoints (YOLOv6/YOLOv7), which can run code; only for files you trust")
    p.add_argument(
        "--image",
        default="tests/images/crowded_474028.jpg",
        help="Path to base input image (default: tests/images/crowded_474028.jpg).",
    )
    p.add_argument("--device", default="auto", help="Device string (auto, cpu, cuda, mps).")
    p.add_argument("--tile-size", type=int, default=640, help="Square tile size for escalation (default: 640).")
    p.add_argument("--overlap", type=float, default=0.2, help="Tile overlap fraction (default: 0.2).")
    p.add_argument("--batch-size", type=int, default=8, help="Batch size for tiled escalation (default: 8).")
    p.add_argument("--accept-conf", type=float, default=0.55, help="QualityGate accept_conf (default: 0.55).")
    p.add_argument("--review-conf", type=float, default=0.25, help="QualityGate review_conf (default: 0.25).")
    p.add_argument("--runs", type=int, default=3, help="Number of passes over the 10-frame stream (default: 3).")
    p.add_argument("--warmup", type=int, default=1, help="Warmup passes over the stream (default: 1).")
    p.add_argument("--cooldown", type=float, default=1.0, help="Seconds to sleep between modes (default: 1).")
    p.add_argument("--out", default=None, help="Optional path to write JSON results.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.tile_size < 1:
        raise ValueError(f"--tile-size must be >= 1, got {args.tile_size}")
    if not (0.0 <= args.overlap < 1.0):
        raise ValueError(f"--overlap must be in [0.0, 1.0), got {args.overlap}")
    if args.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
    if not (0.0 <= args.review_conf <= args.accept_conf <= 1.0):
        raise ValueError(
            f"Expected 0.0 <= --review-conf <= --accept-conf <= 1.0, "
            f"got review_conf={args.review_conf}, accept_conf={args.accept_conf}"
        )
    if args.runs < 1:
        raise ValueError(f"--runs must be >= 1, got {args.runs}")
    if args.warmup < 0:
        raise ValueError(f"--warmup must be >= 0, got {args.warmup}")
    if args.cooldown < 0:
        raise ValueError(f"--cooldown must be >= 0, got {args.cooldown}")

    base_img = read_image(args.image)
    stream = _build_mixed_stream(base_img)

    base_det = odii.load(args.model, weights=args.weights, device=args.device,
                         **({"trust": True} if args.trust else {}))
    loaded_device = str(base_det.device) if base_det.device is not None else "none"
    env = _collect_env(loaded_device)
    _print_env(env)

    iqg = InputQualityGate(
        min_blur=25.0,
        max_dark_ratio=0.90,
        max_bright_ratio=0.95,
        min_std=5.0,
        action="reject",
    )
    gated_det = odii.Pipeline(
        base_det.pre,
        base_det.model,
        base_det.post,
        class_names=base_det.class_names,
        device=base_det.device,
        conf=base_det.conf,
        iou=base_det.iou,
        dtype=base_det.dtype,
        quality_gate=iqg,
    )
    tiled_det = odii.tiled(
        base_det,
        tile_size=args.tile_size,
        overlap=args.overlap,
        full_image=True,
        merge="wbf",
        batch_size=args.batch_size,
    )
    cascade_gate = QualityGate(
        accept_conf=args.accept_conf,
        review_conf=args.review_conf,
        escalate_to=tiled_det,
    )

    def _run_single_pass():
        for _, frame in stream:
            base_det(frame, conf=args.review_conf)

    def _run_always_tiled():
        for _, frame in stream:
            tiled_det(frame, conf=args.review_conf)

    def _run_cascade():
        states: Counter[str] = Counter()
        bad_total = 0
        bad_rejected = 0
        escalated = 0
        for label, frame in stream:
            res = cascade_gate(gated_det, frame)
            states[res.state] += 1
            if res.escalated:
                escalated += 1
            if label.startswith("bad_"):
                bad_total += 1
                if res.state == "REJECT":
                    bad_rejected += 1
        return {
            "states": dict(states),
            "escalated": escalated,
            "bad_total": bad_total,
            "bad_rejected": bad_rejected,
        }

    modes = [
        ("single-pass", _run_single_pass),
        ("always-tiled", _run_always_tiled),
        ("failure-aware cascade", _run_cascade),
    ]

    results: list[dict] = []
    for idx, (mode_name, fn) in enumerate(modes):
        for _ in range(args.warmup):
            fn()
            _sync_device(base_det.device)

        per_frame_ms: list[float] = []
        last_stats: dict | None = None
        for _ in range(args.runs):
            _sync_device(base_det.device)
            t0 = time.perf_counter()
            stats = fn()
            _sync_device(base_det.device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            per_frame_ms.append(elapsed_ms / len(stream))
            if stats is not None:
                last_stats = stats

        arr = np.asarray(per_frame_ms, dtype=np.float64)
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        mean = float(arr.mean())
        fps = (1000.0 / mean) if mean > 0 else 0.0

        bad_intercept_rate: float | None = None
        extra: dict = {}
        if last_stats is not None:
            bad_total = last_stats["bad_total"]
            bad_rejected = last_stats["bad_rejected"]
            bad_intercept_rate = (bad_rejected / bad_total) if bad_total > 0 else None
            extra = {
                "states": last_stats["states"],
                "escalated": last_stats["escalated"],
                "bad_total": bad_total,
                "bad_rejected": bad_rejected,
            }

        results.append(
            {
                "mode": mode_name,
                "model": args.model,
                "frames": len(stream),
                "runs": args.runs,
                "warmup": args.warmup,
                "p50_ms_per_frame": round(p50, 4),
                "p95_ms_per_frame": round(p95, 4),
                "mean_ms_per_frame": round(mean, 4),
                "effective_fps": round(fps, 4),
                "bad_intercept_rate": (
                    round(bad_intercept_rate, 4) if bad_intercept_rate is not None else None
                ),
                **extra,
            }
        )
        if args.cooldown > 0 and idx < len(modes) - 1:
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
                "tile_size": args.tile_size,
                "overlap": args.overlap,
                "batch_size": args.batch_size,
                "accept_conf": args.accept_conf,
                "review_conf": args.review_conf,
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
