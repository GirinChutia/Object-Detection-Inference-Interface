#!/usr/bin/env python3
"""Suite 6: Streaming inference benchmark CLI (det.stream vs naive sync B=1 loop)."""

from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

import odii
from odii.pipeline import read_image

_IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})


def _parse_int_list(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals or any(v < 1 for v in vals):
        raise argparse.ArgumentTypeError(f"Expected positive comma-separated ints, got {raw!r}")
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


def _rss_mb() -> float:
    """Return process peak RSS in MiB (resource.getrusage uses bytes on macOS, KiB on Linux)."""
    ru_maxrss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return ru_maxrss / (1024.0 * 1024.0)
    return ru_maxrss / 1024.0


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
    print(
        "| method | batch_size | prefetch | frames | FPS | p50 (ms) | p95 (ms) "
        "| steady RSS (MB) | peak RSS (MB) |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        print(
            f"| {r['method']} | {r['batch_size']} | {r['prefetch']} | {r['frames']} | "
            f"{r['fps']:.2f} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | "
            f"{r['steady_rss_mb']:.1f} | {r['peak_rss_mb']:.1f} |"
        )


def _create_synthetic_video(out_path: Path, n_frames: int, width: int = 640, height: int = 480) -> Path:
    """Generate a temporary synthetic AVI clip for streaming benchmarks."""
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(out_path), fourcc, 30.0, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for synthetic clip: {out_path}")
    try:
        base = np.full((height, width, 3), fill_value=32, dtype=np.uint8)
        for i in range(n_frames):
            frame = base.copy()
            x = (i * 11) % max(1, width - 120)
            y = (i * 7) % max(1, height - 100)
            cv2.rectangle(frame, (x, y), (x + 120, y + 100), (40, 200, 90), -1)
            cv2.circle(frame, ((width - x) % width, (y + 60) % height), 35, (200, 120, 40), -1)
            writer.write(frame)
    finally:
        writer.release()
    return out_path


def _iter_naive_frames(source: Path, max_frames: int):
    if source.is_dir():
        img_paths = sorted(
            child
            for child in source.iterdir()
            if child.is_file() and child.suffix.lower() in _IMAGE_EXTS
        )
        for p in img_paths[:max_frames]:
            yield read_image(p)
        return

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError(f"Could not open video source: {source!r}")
    try:
        count = 0
        while count < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            yield frame
            count += 1
    finally:
        cap.release()


def _bench_naive(det, source: Path, max_frames: int) -> dict:
    latencies_ms: list[float] = []
    rss_samples: list[float] = []

    _sync_device(det.device)
    t_start = time.perf_counter()
    for frame in _iter_naive_frames(source, max_frames):
        t0 = time.perf_counter()
        det(frame)
        _sync_device(det.device)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        rss_samples.append(_rss_mb())
    _sync_device(det.device)
    elapsed_s = time.perf_counter() - t_start

    return _summarize_run(
        method="naive sync B=1",
        batch_size=1,
        prefetch=0,
        latencies_ms=latencies_ms,
        rss_samples=rss_samples,
        elapsed_s=elapsed_s,
    )


def _bench_stream(det, source: Path, max_frames: int, prefetch: int, batch_size: int) -> dict:
    latencies_ms: list[float] = []
    rss_samples: list[float] = []

    _sync_device(det.device)
    t_start = time.perf_counter()
    for fr in det.stream(source, prefetch=prefetch, batch_size=batch_size, max_frames=max_frames):
        latencies_ms.append(fr.latency_ms)
        rss_samples.append(_rss_mb())
    _sync_device(det.device)
    elapsed_s = time.perf_counter() - t_start

    return _summarize_run(
        method=f"det.stream (B={batch_size})",
        batch_size=batch_size,
        prefetch=prefetch,
        latencies_ms=latencies_ms,
        rss_samples=rss_samples,
        elapsed_s=elapsed_s,
    )


def _summarize_run(
    *,
    method: str,
    batch_size: int,
    prefetch: int,
    latencies_ms: list[float],
    rss_samples: list[float],
    elapsed_s: float,
) -> dict:
    n = len(latencies_ms)
    if n == 0:
        return {
            "method": method,
            "batch_size": batch_size,
            "prefetch": prefetch,
            "frames": 0,
            "elapsed_s": round(elapsed_s, 4),
            "fps": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "steady_rss_mb": round(_rss_mb(), 2),
            "peak_rss_mb": round(_rss_mb(), 2),
        }

    arr = np.asarray(latencies_ms, dtype=np.float64)
    tail_start = n // 2
    steady_rss = float(np.median(rss_samples[tail_start:])) if rss_samples else _rss_mb()
    peak_rss = float(max(rss_samples)) if rss_samples else _rss_mb()
    fps = (n / elapsed_s) if elapsed_s > 0 else 0.0
    return {
        "method": method,
        "batch_size": batch_size,
        "prefetch": prefetch,
        "frames": n,
        "elapsed_s": round(elapsed_s, 4),
        "fps": round(fps, 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "steady_rss_mb": round(steady_rss, 2),
        "peak_rss_mb": round(peak_rss, 2),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Suite 6: Benchmark ODII streaming inference (det.stream vs naive sync B=1)."
    )
    p.add_argument("--model", required=True, help="Registered ODII model name (e.g. yolov7).")
    p.add_argument("--weights", default=None, help="Path to model weights file.")
    p.add_argument(
        "--source",
        default=None,
        help="Path to video file or image directory (if omitted, generates a synthetic AVI clip).",
    )
    p.add_argument(
        "--frames",
        type=int,
        default=120,
        help="Number of frames to process per method (default: 120).",
    )
    p.add_argument("--device", default="auto", help="Device string (auto, cpu, cuda, mps).")
    p.add_argument("--prefetch", type=int, default=4, help="Prefetch queue size (default: 4).")
    p.add_argument(
        "--batch-sizes",
        type=_parse_int_list,
        default=[1, 4, 8],
        help="Comma-separated batch sizes for det.stream (default: 1,4,8).",
    )
    p.add_argument("--warmup", type=int, default=5, help="Warmup iterations (default: 5).")
    p.add_argument(
        "--cooldown",
        type=float,
        default=5.0,
        help="Seconds to sleep between configs (default: 5).",
    )
    p.add_argument("--out", default=None, help="Optional path to write JSON results.")
    return p.parse_args(argv)


def _run_suite(args: argparse.Namespace, source_path: Path, synthetic: bool) -> int:
    det = odii.load(args.model, weights=args.weights, device=args.device)
    loaded_device = str(det.device) if det.device is not None else "none"
    env = _collect_env(loaded_device)
    _print_env(env)

    if args.warmup > 0:
        det.warmup(n=args.warmup)
        _sync_device(det.device)

    runners: list[Callable[[], dict]] = [
        lambda: _bench_naive(det, source_path, args.frames),
        *[
            (lambda bs=bs: _bench_stream(det, source_path, args.frames, args.prefetch, bs))
            for bs in args.batch_sizes
        ],
    ]

    results: list[dict] = []
    for idx, runner in enumerate(runners):
        row = runner()
        row["model"] = args.model
        row["synthetic_source"] = synthetic
        results.append(row)
        if args.cooldown > 0 and idx < len(runners) - 1:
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
                "source": None if synthetic else str(source_path),
                "synthetic_source": synthetic,
                "frames": args.frames,
                "device": loaded_device,
                "prefetch": args.prefetch,
                "batch_sizes": args.batch_sizes,
                "warmup": args.warmup,
                "cooldown": args.cooldown,
            },
            "results": results,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.frames < 1:
        raise ValueError(f"--frames must be >= 1, got {args.frames}")
    if args.prefetch < 1:
        raise ValueError(f"--prefetch must be >= 1, got {args.prefetch}")
    if args.warmup < 0:
        raise ValueError(f"--warmup must be >= 0, got {args.warmup}")
    if args.cooldown < 0:
        raise ValueError(f"--cooldown must be >= 0, got {args.cooldown}")

    if args.source is not None:
        source_path = Path(args.source)
        if not source_path.exists():
            raise FileNotFoundError(f"Source path not found: {source_path}")
        return _run_suite(args, source_path, synthetic=False)

    with tempfile.TemporaryDirectory(prefix="odii_suite_streaming_") as tmp:
        clip_path = _create_synthetic_video(Path(tmp) / "synthetic.avi", n_frames=args.frames)
        return _run_suite(args, clip_path, synthetic=True)


if __name__ == "__main__":
    raise SystemExit(main())
