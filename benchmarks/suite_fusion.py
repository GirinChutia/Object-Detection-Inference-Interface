#!/usr/bin/env python3
"""M2 box fusion and suppression kernel benchmark CLI."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from odii import _kernels

try:
    import ensemble_boxes  # type: ignore[import-not-found]
except ImportError:
    ensemble_boxes = None


def _parse_int_list(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals or any(v < 1 for v in vals):
        raise argparse.ArgumentTypeError(f"Expected positive comma-separated ints, got {raw!r}")
    return vals


def _collect_env() -> dict[str, str]:
    torch = sys.modules.get("torch")
    torch_ver = getattr(torch, "__version__", "not loaded")
    eb_ver = getattr(ensemble_boxes, "__version__", "installed") if ensemble_boxes else "not installed"
    return {
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "kernels_backend": _kernels.BACKEND,
        "ensemble_boxes": str(eb_ver),
        "torch": str(torch_ver),
    }


def _print_env(env: dict[str, str]) -> None:
    print("## Environment")
    for k, v in env.items():
        print(f"- **{k}:** {v}")
    print()


def _print_markdown_table(rows: list[dict]) -> None:
    print("| op | backend | count | sources | classes | p50 (ms) | p95 (ms) | mean (ms) |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        print(
            f"| {r['op']} | {r['backend']} | {r['count']} | {r['sources']} | {r['classes']} | "
            f"{r['p50_ms']:.3f} | {r['p95_ms']:.3f} | {r['mean_ms']:.3f} |"
        )


def _generate_boxes(
    total_boxes: int,
    sources: int,
    num_classes: int,
    seed: int = 42,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    """Generate clustered normalized ``xyxy`` boxes in ``[0, 1]`` for fusion benchmarks."""
    rng = np.random.default_rng(seed)
    n_clusters = max(1, total_boxes // max(2, sources * 2))
    centers = rng.uniform(0.1, 0.9, size=(n_clusters, 2)).astype(np.float32)
    sizes = rng.uniform(0.05, 0.20, size=(n_clusters, 2)).astype(np.float32)
    cluster_labels = rng.integers(0, num_classes, size=n_clusters, dtype=np.int64)

    base = total_boxes // sources
    remainder = total_boxes % sources

    boxes_list: list[np.ndarray] = []
    scores_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []

    for src in range(sources):
        n_src = base + (1 if src < remainder else 0)
        c_idx = rng.integers(0, n_clusters, size=n_src)
        jitter_c = rng.normal(0.0, 0.015, size=(n_src, 2)).astype(np.float32)
        jitter_s = rng.normal(0.0, 0.010, size=(n_src, 2)).astype(np.float32)
        c = centers[c_idx] + jitter_c
        s = np.clip(sizes[c_idx] + jitter_s, 0.02, 0.40)

        x1 = np.clip(c[:, 0] - s[:, 0] * 0.5, 0.0, 0.98)
        y1 = np.clip(c[:, 1] - s[:, 1] * 0.5, 0.0, 0.98)
        x2 = np.clip(np.maximum(x1 + 0.01, c[:, 0] + s[:, 0] * 0.5), 0.01, 1.0)
        y2 = np.clip(np.maximum(y1 + 0.01, c[:, 1] + s[:, 1] * 0.5), 0.01, 1.0)

        boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)
        scores = rng.uniform(0.1, 0.99, size=n_src).astype(np.float32)
        labels = cluster_labels[c_idx].astype(np.int64)

        boxes_list.append(boxes)
        scores_list.append(scores)
        labels_list.append(labels)

    all_boxes = np.concatenate(boxes_list, axis=0)
    all_scores = np.concatenate(scores_list, axis=0)
    return boxes_list, scores_list, labels_list, all_boxes, all_scores


def _bench_op(fn: Callable[[], object], warmup: int, runs: int) -> tuple[float, float, float]:
    for _ in range(warmup):
        fn()
    times_ms = np.empty(runs, dtype=np.float64)
    for i in range(runs):
        t0 = time.perf_counter()
        fn()
        times_ms[i] = (time.perf_counter() - t0) * 1000.0
    return (
        float(np.percentile(times_ms, 50)),
        float(np.percentile(times_ms, 95)),
        float(times_ms.mean()),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Benchmark ODII box fusion and suppression kernels."
    )
    p.add_argument(
        "--counts",
        type=_parse_int_list,
        default=[200, 1000, 3000],
        help="Comma-separated total box counts (default: 200,1000,3000).",
    )
    p.add_argument(
        "--sources",
        type=int,
        default=3,
        help="Number of ensemble/TTA sources for WBF (default: 3).",
    )
    p.add_argument(
        "--classes",
        type=int,
        default=10,
        help="Number of classes (default: 10).",
    )
    p.add_argument("--runs", type=int, default=20, help="Timed runs per config (default: 20).")
    p.add_argument("--warmup", type=int, default=3, help="Warmup runs per config (default: 3).")
    p.add_argument("--out", default=None, help="Optional path to write JSON results.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.sources < 1:
        raise ValueError(f"--sources must be >= 1, got {args.sources}")
    if args.classes < 1:
        raise ValueError(f"--classes must be >= 1, got {args.classes}")
    if args.runs < 1:
        raise ValueError(f"--runs must be >= 1, got {args.runs}")
    if args.warmup < 0:
        raise ValueError(f"--warmup must be >= 0, got {args.warmup}")

    env = _collect_env()
    _print_env(env)

    results: list[dict] = []
    for count in args.counts:
        boxes_list, scores_list, labels_list, all_boxes, all_scores = _generate_boxes(
            total_boxes=count,
            sources=args.sources,
            num_classes=args.classes,
        )

        ops: list[tuple[str, str, Callable[[], object]]] = [
            (
                "wbf",
                _kernels.BACKEND,
                lambda bl=boxes_list, sl=scores_list, ll=labels_list: _kernels.wbf(
                    bl, sl, ll, iou_threshold=0.55
                ),
            ),
            (
                "soft_nms",
                _kernels.BACKEND,
                lambda ab=all_boxes, asc=all_scores: _kernels.soft_nms(
                    ab, asc, iou_threshold=0.5, sigma=0.5, score_threshold=0.001
                ),
            ),
            (
                "diou_nms",
                _kernels.BACKEND,
                lambda ab=all_boxes, asc=all_scores: _kernels.diou_nms(
                    ab, asc, iou_threshold=0.5
                ),
            ),
        ]

        if ensemble_boxes is not None:
            eb_boxes = [b.tolist() for b in boxes_list]
            eb_scores = [s.tolist() for s in scores_list]
            eb_labels = [lbl.tolist() for lbl in labels_list]
            ops.append(
                (
                    "wbf",
                    "ensemble_boxes",
                    lambda bl=eb_boxes, sl=eb_scores, ll=eb_labels: ensemble_boxes.weighted_boxes_fusion(
                        bl, sl, ll, iou_thr=0.55
                    ),
                )
            )

        for op_name, backend, fn in ops:
            p50, p95, mean = _bench_op(fn, warmup=args.warmup, runs=args.runs)
            results.append(
                {
                    "op": op_name,
                    "backend": backend,
                    "count": count,
                    "sources": args.sources,
                    "classes": args.classes,
                    "runs": args.runs,
                    "warmup": args.warmup,
                    "p50_ms": round(p50, 4),
                    "p95_ms": round(p95, 4),
                    "mean_ms": round(mean, 4),
                }
            )

    _print_markdown_table(results)

    if args.out is not None:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "env": env,
            "config": {
                "counts": args.counts,
                "sources": args.sources,
                "classes": args.classes,
                "runs": args.runs,
                "warmup": args.warmup,
            },
            "results": results,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
