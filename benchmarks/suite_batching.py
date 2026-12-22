#!/usr/bin/env python3
"""M1 batching and dtype latency/throughput benchmark CLI."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import odii
from odii.pipeline import read_image


def _parse_int_list(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals or any(v < 1 for v in vals):
        raise argparse.ArgumentTypeError(f"Expected positive comma-separated ints, got {raw!r}")
    return vals


def _parse_str_list(raw: str) -> list[str]:
    vals = [x.strip() for x in raw.split(",") if x.strip()]
    if not vals:
        raise argparse.ArgumentTypeError(f"Expected comma-separated values, got {raw!r}")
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
        "torch": torch_ver,
        "opencv": cv2.__version__,
        "device": device_label,
    }


def _print_env(env: dict[str, str]) -> None:
    print("## Environment")
    for k, v in env.items():
        print(f"- **{k}:** {v}")
    print()


def _print_markdown_table(rows: list[dict]) -> None:
    print("| dtype | batch_size | p50 (ms/img) | p95 (ms/img) | mean (ms/img) | FPS |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        print(
            f"| {r['dtype']} | {r['batch_size']} | "
            f"{r['p50_ms_per_img']:.2f} | {r['p95_ms_per_img']:.2f} | "
            f"{r['mean_ms_per_img']:.2f} | {r['fps']:.2f} |"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Benchmark ODII model batching and dtype latency/throughput."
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
        "--batch-sizes",
        type=_parse_int_list,
        default=[1, 4, 8],
        help="Comma-separated batch sizes (default: 1,4,8).",
    )
    p.add_argument(
        "--dtypes",
        type=_parse_str_list,
        default=["fp32", "fp16"],
        help="Comma-separated dtypes (default: fp32,fp16).",
    )
    p.add_argument(
        "--fixed-size",
        action="store_true",
        help="Enable fixed_size=True when loading the model.",
    )
    p.add_argument("--runs", type=int, default=30, help="Timed runs per config (default: 30).")
    p.add_argument("--warmup", type=int, default=5, help="Warmup iterations per dtype (default: 5).")
    p.add_argument(
        "--cooldown",
        type=float,
        default=5.0,
        help="Seconds to sleep between configs (default: 5).",
    )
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

    img = read_image(args.image)
    configs = [(dt, bs) for dt in args.dtypes for bs in args.batch_sizes]
    results: list[dict] = []
    loaded_device = args.device
    env_printed = False

    det = None
    active_dtype = None

    for idx, (dtype, bs) in enumerate(configs):
        if dtype != active_dtype:
            load_kwargs: dict = {
                "weights": args.weights,
                "device": args.device,
                "dtype": dtype,
            }
            if args.fixed_size:
                load_kwargs["fixed_size"] = True
            if args.trust:
                load_kwargs["trust"] = True
            det = odii.load(args.model, **load_kwargs)
            loaded_device = str(det.device) if det.device is not None else "none"
            active_dtype = dtype
            if not env_printed:
                env = _collect_env(loaded_device)
                _print_env(env)
                env_printed = True
            if args.warmup > 0:
                det.warmup(n=args.warmup)
                _sync_device(det.device)

        assert det is not None
        batch_imgs = [img] * bs
        times_ms_per_img: list[float] = []

        for _ in range(args.runs):
            _sync_device(det.device)
            t0 = time.perf_counter()
            det(batch_imgs, batch_size=bs)
            _sync_device(det.device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            times_ms_per_img.append(elapsed_ms / bs)

        arr = np.asarray(times_ms_per_img, dtype=np.float64)
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        mean = float(arr.mean())
        fps = float(1000.0 / mean) if mean > 0 else 0.0
        results.append(
            {
                "model": args.model,
                "dtype": dtype,
                "batch_size": bs,
                "fixed_size": args.fixed_size,
                "runs": args.runs,
                "warmup": args.warmup,
                "p50_ms_per_img": round(p50, 4),
                "p95_ms_per_img": round(p95, 4),
                "mean_ms_per_img": round(mean, 4),
                "fps": round(fps, 4),
            }
        )

        if args.cooldown > 0 and idx < len(configs) - 1:
            time.sleep(args.cooldown)

    _print_markdown_table(results)

    if args.out is not None:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "env": _collect_env(loaded_device),
            "config": {
                "model": args.model,
                "weights": args.weights,
                "image": args.image,
                "device": loaded_device,
                "batch_sizes": args.batch_sizes,
                "dtypes": args.dtypes,
                "fixed_size": args.fixed_size,
                "runs": args.runs,
                "warmup": args.warmup,
                "cooldown": args.cooldown,
            },
            "results": results,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
