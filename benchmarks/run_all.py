#!/usr/bin/env python3
"""Run the ODII benchmark suites and collect their output in one folder.

Each suite runs in its own process (clean peak-RSS and import state). For every suite,
``<out>/<suite>.json`` holds the raw data and ``<out>/<suite>.md`` the printed tables.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent

# name -> (script, needs a model)
SUITES = {
    "batching": ("suite_batching.py", True),
    "fusion": ("suite_fusion.py", False),
    "tiling": ("suite_tiling.py", True),
    "tta": ("suite_tta.py", True),
    "cascade": ("suite_cascade.py", True),
    "streaming": ("suite_streaming.py", True),
    "deployment": ("suite_deployment.py", True),
}


def build_command(name: str, args: argparse.Namespace, out_dir: Path) -> list[str]:
    script, needs_model = SUITES[name]
    cmd = [sys.executable, str(_HERE / script), "--out", str(out_dir / f"{name}.json")]
    if needs_model:
        cmd += ["--model", args.model, "--weights", args.weights]
        if args.trust:
            cmd.append("--trust")
    if name == "deployment":
        # suite 3 is CPU-only and compares against a bundle when one is given
        if args.bundle:
            cmd += ["--bundle", args.bundle]
    elif needs_model:
        cmd += ["--device", args.device]
    return cmd


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run ODII benchmark suites.")
    p.add_argument("--model", default="yolox-s", help="registered model name (default: yolox-s)")
    p.add_argument("--weights", help="weights for --model (needed by model suites)")
    p.add_argument("--bundle", help="exported ONNX bundle, compared in the deployment suite")
    p.add_argument("--device", default="auto")
    p.add_argument("--trust", action="store_true",
                   help="allow pickled checkpoints (YOLOv6/YOLOv7), which can run code")
    p.add_argument("--suites", default=",".join(SUITES), help="comma-separated subset")
    p.add_argument("--cooldown", type=float, default=0.0,
                   help="seconds between suites (use ~10 on fanless laptops)")
    p.add_argument("--out", default=str(_HERE / "results"))
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    names = [s.strip() for s in args.suites.split(",") if s.strip()]
    unknown = [n for n in names if n not in SUITES]
    if unknown:
        print(f"error: unknown suite(s) {unknown}; choose from {list(SUITES)}", file=sys.stderr)
        return 2
    if not args.weights and any(SUITES[n][1] for n in names):
        print("error: --weights is required for model suites", file=sys.stderr)
        return 2

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    failed: list[str] = []
    for i, name in enumerate(names):
        if i and args.cooldown > 0:
            time.sleep(args.cooldown)
        print(f"== {name}", flush=True)
        proc = subprocess.run(build_command(name, args, out_dir), check=False,
                              capture_output=True, text=True)
        (out_dir / f"{name}.md").write_text(proc.stdout, encoding="utf-8")
        print(proc.stdout)
        if proc.returncode != 0:
            failed.append(name)
            print(proc.stderr, file=sys.stderr)

    print(f"{len(names) - len(failed)}/{len(names)} suites passed; results in {out_dir}")
    if failed:
        print(f"failed: {', '.join(failed)}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
