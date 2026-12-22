#!/usr/bin/env python3
"""M5 Suite 3 deployment benchmark CLI (ONNX bundle vs PyTorch runtime)."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _collect_env() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    def _pkg_version(name: str) -> str:
        try:
            return version(name)
        except PackageNotFoundError:
            return "not installed"

    return {
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "torch": _pkg_version("torch"),
        "onnxruntime": _pkg_version("onnxruntime"),
    }


def _print_env(env: dict[str, str]) -> None:
    print("## Environment")
    for k, v in env.items():
        print(f"- **{k}:** {v}")
    print()


def _measure_import_cold_start_ms() -> dict[str, Any]:
    """Measure ``import odii`` wall time in a fresh Python subprocess."""
    code = (
        "import json, sys, time; "
        "t0 = time.perf_counter(); "
        "import odii; "
        "elapsed_ms = (time.perf_counter() - t0) * 1000.0; "
        "print(json.dumps({'import_ms': round(elapsed_ms, 4), 'torch_loaded': 'torch' in sys.modules}))"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _run_target_subprocess(
    mode: str,
    target: str,
    *,
    weights: str | None,
    image_path: str,
    runs: int,
    warmup: int,
    trust: bool = False,
) -> dict[str, Any]:
    """Benchmark a single runtime target (``onnx`` bundle or ``torch`` model) in a fresh process.

    Running each target in its own subprocess ensures accurate cumulative peak RSS
    and guarantees that PyTorch imports never contaminate ONNX measurements.
    """
    worker_code = r"""
import json, resource, sys, time
import numpy as np
import odii
from odii.pipeline import read_image

mode = sys.argv[1]
target = sys.argv[2]
weights = sys.argv[3] or None
image_path = sys.argv[4]
runs = int(sys.argv[5])
warmup = int(sys.argv[6])
trust = sys.argv[7] == "1"

img = read_image(image_path)

t_load_0 = time.perf_counter()
if mode == "onnx":
    det = odii.load(target, providers=["CPUExecutionProvider"])
else:
    det = odii.load(target, weights=weights, device="cpu", **({"trust": True} if trust else {}))
load_ms = (time.perf_counter() - t_load_0) * 1000.0

for _ in range(warmup):
    det(img)

latencies_ms = []
for _ in range(runs):
    t0 = time.perf_counter()
    det(img)
    latencies_ms.append((time.perf_counter() - t0) * 1000.0)

arr = np.asarray(latencies_ms, dtype=np.float64)
p50 = float(np.percentile(arr, 50))
p95 = float(np.percentile(arr, 95))
mean = float(arr.mean())

ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
# macOS reports ru_maxrss in bytes; Linux reports kilobytes.
rss_mib = (ru / (1024.0 * 1024.0)) if sys.platform == "darwin" else (ru / 1024.0)

payload = {
    "mode": mode,
    "target": target,
    "torch_loaded": "torch" in sys.modules,
    "load_ms": round(load_ms, 4),
    "p50_ms": round(p50, 4),
    "p95_ms": round(p95, 4),
    "mean_ms": round(mean, 4),
    "peak_rss_mib": round(rss_mib, 2),
    "runs": runs,
    "warmup": warmup,
}
print(json.dumps(payload))
"""
    import_info = _measure_import_cold_start_ms()
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            worker_code,
            mode,
            target,
            weights or "",
            image_path,
            str(runs),
            str(warmup),
            "1" if trust else "0",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    result["import_ms"] = import_info["import_ms"]
    return result


def _measure_parity(
    bundle_dir: str,
    model_name: str,
    weights: str | None,
    image_path: str,
    trust: bool = False,
) -> dict[str, Any]:
    """Run ``odii.diff`` comparing the PyTorch model (baseline) against the ONNX bundle."""
    import odii

    baseline = odii.load(model_name, weights=weights, device="cpu",
                         **({"trust": True} if trust else {}))
    candidate = odii.load(bundle_dir, providers=["CPUExecutionProvider"])
    report = odii.diff(baseline, candidate, [image_path])
    return report.summary()


def _query_docker_image_sizes(tags: tuple[str, ...] = ("odii-bench:onnx", "odii-bench:torch")) -> dict[str, Any]:
    """Inspect Docker image sizes for the given tags via ``docker images``."""
    sizes: dict[str, Any] = {}
    for tag in tags:
        try:
            proc = subprocess.run(
                ["docker", "images", "--format", "{{.Size}}", tag],
                check=False,
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                sizes[tag] = proc.stdout.strip().splitlines()[0]
            else:
                sizes[tag] = None
        except FileNotFoundError:
            sizes[tag] = None
    return sizes


def _print_markdown_table(rows: list[dict[str, Any]]) -> None:
    print(
        "| runtime | target | torch_loaded | import (ms) | load (ms) "
        "| p50 (ms) | p95 (ms) | peak RSS (MiB) |"
    )
    print("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        print(
            f"| {r['mode']} | {r['target']} | {r['torch_loaded']} | "
            f"{r['import_ms']:.2f} | {r['load_ms']:.2f} | "
            f"{r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['peak_rss_mib']:.2f} |"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Suite 3 deployment benchmark: ONNX bundle vs PyTorch runtime."
    )
    p.add_argument("--bundle", default=None, help="Path to exported ODII ONNX bundle directory.")
    p.add_argument("--model", default=None, help="Registered ODII PyTorch model name (e.g. yolov7).")
    p.add_argument("--weights", default=None, help="Path to PyTorch model weights file.")
    p.add_argument("--trust", action="store_true",
                   help="allow pickled checkpoints (YOLOv6/YOLOv7), which can run code; only for files you trust")
    p.add_argument(
        "--image",
        default="tests/images/test_image.jpg",
        help="Path to input image (default: tests/images/test_image.jpg).",
    )
    p.add_argument("--runs", type=int, default=20, help="Timed runs per target (default: 20).")
    p.add_argument("--warmup", type=int, default=5, help="Warmup iterations per target (default: 5).")
    p.add_argument(
        "--cooldown",
        type=float,
        default=2.0,
        help="Seconds to sleep between targets (default: 2).",
    )
    p.add_argument(
        "--docker",
        action="store_true",
        help="Query Docker image sizes for odii-bench:onnx and odii-bench:torch.",
    )
    p.add_argument("--out", default=None, help="Optional path to write UTF-8 JSON results.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.runs < 1:
        raise ValueError(f"--runs must be >= 1, got {args.runs}")
    if args.warmup < 0:
        raise ValueError(f"--warmup must be >= 0, got {args.warmup}")
    if args.cooldown < 0:
        raise ValueError(f"--cooldown must be >= 0, got {args.cooldown}")
    if not args.bundle and not args.model and not args.docker:
        raise ValueError("Provide at least one of --bundle, --model, or --docker.")

    env = _collect_env()
    _print_env(env)

    targets: list[tuple[str, str]] = []
    if args.bundle:
        targets.append(("onnx", args.bundle))
    if args.model:
        targets.append(("torch", args.model))

    results: list[dict[str, Any]] = []
    for idx, (mode, target) in enumerate(targets):
        res = _run_target_subprocess(
            mode,
            target,
            weights=args.weights if mode == "torch" else None,
            image_path=args.image,
            runs=args.runs,
            warmup=args.warmup,
            trust=args.trust,
        )
        results.append(res)
        if args.cooldown > 0 and idx < len(targets) - 1:
            time.sleep(args.cooldown)

    if results:
        _print_markdown_table(results)

    parity: dict[str, Any] | None = None
    if args.bundle and args.model:
        print()
        parity = _measure_parity(args.bundle, args.model, args.weights, args.image, args.trust)
        print("## Parity (`odii.diff`)")
        print(
            f"- **matched:** {parity['total_matched']} | "
            f"**miss_rate:** {parity['miss_rate']:.4f} | "
            f"**mean_iou:** {parity['mean_iou']:.4f} | "
            f"**mean_score_delta:** {parity['mean_score_delta']:.4f}"
        )

    docker_sizes: dict[str, Any] | None = None
    if args.docker:
        print()
        docker_sizes = _query_docker_image_sizes()
        print("## Docker Image Sizes")
        print("| image | size |")
        print("| --- | --- |")
        for tag, size in docker_sizes.items():
            print(f"| {tag} | {size if size is not None else 'not found'} |")

    if args.out is not None:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "env": env,
            "config": {
                "bundle": args.bundle,
                "model": args.model,
                "weights": args.weights,
                "image": args.image,
                "runs": args.runs,
                "warmup": args.warmup,
                "cooldown": args.cooldown,
                "docker": args.docker,
            },
            "results": results,
            "parity": parity,
            "docker_sizes": docker_sizes,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
