#!/usr/bin/env python3
"""Suite 1: Tiled inference benchmark CLI (batched vs sequential + optional baselines)."""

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
from odii.pipeline import read_image

try:
    import supervision as sv  # type: ignore[import-not-found]
except ImportError:
    sv = None

try:
    import sahi  # type: ignore[import-not-found]
except ImportError:
    sahi = None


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
    sv_ver = getattr(sv, "__version__", "installed") if sv is not None else "not installed"
    sahi_ver = getattr(sahi, "__version__", "installed") if sahi is not None else "not installed"
    return {
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "torch": str(torch_ver),
        "opencv": cv2.__version__,
        "supervision": str(sv_ver),
        "sahi": str(sahi_ver),
        "device": device_label,
    }


def _print_env(env: dict[str, str]) -> None:
    print("## Environment")
    for k, v in env.items():
        print(f"- **{k}:** {v}")
    print()


def _print_markdown_table(rows: list[dict]) -> None:
    print("| method | batch_size | p50 (ms) | p95 (ms) | mean (ms) | speedup | FPS |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        print(
            f"| {r['method']} | {r['batch_size']} | "
            f"{r['p50_ms']:.2f} | {r['p95_ms']:.2f} | "
            f"{r['mean_ms']:.2f} | {r['speedup']:.2f}x | {r['fps']:.2f} |"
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


def _build_sv_slicer(det, tile_size: int, overlap: float):
    assert sv is not None
    stride = max(1, round(tile_size * (1.0 - overlap)))
    overlap_wh = (max(0, tile_size - stride), max(0, tile_size - stride))

    def _callback(tile: np.ndarray):
        res = det(tile)
        if len(res) == 0:
            return sv.Detections.empty()
        return sv.Detections(
            xyxy=res.xyxy,
            confidence=res.scores,
            class_id=res.class_ids,
        )

    return sv.InferenceSlicer(
        callback=_callback,
        slice_wh=(tile_size, tile_size),
        overlap_wh=overlap_wh,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Suite 1: Benchmark ODII tiled inference (batched vs sequential)."
    )
    p.add_argument("--model", required=True, help="Registered ODII model name (e.g. yolov7).")
    p.add_argument("--weights", default=None, help="Path to model weights file.")
    p.add_argument("--trust", action="store_true",
                   help="allow pickled checkpoints (YOLOv6/YOLOv7), which can run code; only for files you trust")
    p.add_argument(
        "--image",
        default="tests/images/crowded_474028.jpg",
        help="Path to input image (default: tests/images/crowded_474028.jpg).",
    )
    p.add_argument("--device", default="auto", help="Device string (auto, cpu, cuda, mps).")
    p.add_argument("--tile-size", type=int, default=640, help="Square tile size in pixels (default: 640).")
    p.add_argument("--overlap", type=float, default=0.2, help="Tile overlap fraction in [0, 1) (default: 0.2).")
    p.add_argument("--batch-size", type=int, default=8, help="Batched tile batch size (default: 8).")
    p.add_argument("--runs", type=int, default=20, help="Timed runs per method (default: 20).")
    p.add_argument("--warmup", type=int, default=3, help="Warmup iterations per method (default: 3).")
    p.add_argument("--cooldown", type=float, default=1.0, help="Seconds to sleep between methods (default: 1).")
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
    if args.runs < 1:
        raise ValueError(f"--runs must be >= 1, got {args.runs}")
    if args.warmup < 0:
        raise ValueError(f"--warmup must be >= 0, got {args.warmup}")
    if args.cooldown < 0:
        raise ValueError(f"--cooldown must be >= 0, got {args.cooldown}")

    img = read_image(args.image)
    det = odii.load(args.model, weights=args.weights, device=args.device,
                    **({"trust": True} if args.trust else {}))
    loaded_device = str(det.device) if det.device is not None else "none"
    env = _collect_env(loaded_device)
    _print_env(env)

    tiled_seq = odii.tiled(
        det,
        tile_size=args.tile_size,
        overlap=args.overlap,
        full_image=True,
        merge="wbf",
        batch_size=1,
    )
    tiled_batched = odii.tiled(
        det,
        tile_size=args.tile_size,
        overlap=args.overlap,
        full_image=True,
        merge="wbf",
        batch_size=args.batch_size,
    )

    methods: list[tuple[str, int, Callable[[], object]]] = [
        ("odii.tiled (sequential)", 1, lambda: tiled_seq(img)),
        (f"odii.tiled (batched B={args.batch_size})", args.batch_size, lambda: tiled_batched(img)),
    ]

    if sv is not None and hasattr(sv, "InferenceSlicer"):
        slicer = _build_sv_slicer(det, args.tile_size, args.overlap)
        methods.append(("supervision.InferenceSlicer", 1, lambda: slicer(img)))

    results: list[dict] = []
    seq_mean_ms: float | None = None

    for idx, (name, bs, fn) in enumerate(methods):
        p50, p95, mean = _bench_fn(fn, det.device, warmup=args.warmup, runs=args.runs)
        if seq_mean_ms is None:
            seq_mean_ms = mean
        speedup = (seq_mean_ms / mean) if mean > 0 else 0.0
        fps = (1000.0 / mean) if mean > 0 else 0.0
        results.append(
            {
                "method": name,
                "model": args.model,
                "batch_size": bs,
                "tile_size": args.tile_size,
                "overlap": args.overlap,
                "image_shape": list(img.shape),
                "runs": args.runs,
                "warmup": args.warmup,
                "p50_ms": round(p50, 4),
                "p95_ms": round(p95, 4),
                "mean_ms": round(mean, 4),
                "speedup": round(speedup, 4),
                "fps": round(fps, 4),
            }
        )
        if args.cooldown > 0 and idx < len(methods) - 1:
            time.sleep(args.cooldown)

    _print_markdown_table(results)

    if sahi is None:
        print("\n_Note: `sahi` not installed; skipped SAHI baseline._")
    else:
        print(
            "\n_Note: `sahi` is installed; integrate a model-specific "
            "AutoDetectionModel wrapper to include it in this comparison._"
        )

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
