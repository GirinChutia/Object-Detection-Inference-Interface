"""Latency and memory profiler (``odii.bench``). Never imports ``torch`` itself."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ..pipeline import Pipeline, _concat_batch, _load_for, _shape_key

_STAGES = ("pre", "model", "post")


def _device_type(detector: Any) -> str:
    device = getattr(detector, "device", None)
    if device is not None:
        return str(getattr(device, "type", device)).split(":")[0]
    inner = getattr(detector, "detector", None) or getattr(detector, "primary", None)
    if inner is not None and inner is not detector:
        return _device_type(inner)
    inners = getattr(detector, "detectors", None)
    if inners:
        return _device_type(inners[0])
    return "cpu"


def _sync(device_type: str) -> None:
    """Wait for queued GPU work so timestamps cover the actual computation."""
    torch = sys.modules.get("torch")
    if torch is None:
        return
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device_type == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()


def _peak_rss_mib() -> float | None:
    try:
        import resource
    except ImportError:  # Windows
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0


def _vram_mib(device_type: str) -> float | None:
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    if device_type == "cuda" and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    if device_type == "mps" and torch.backends.mps.is_available():
        return torch.mps.driver_allocated_memory() / (1024.0 * 1024.0)
    return None


def _time_stages(pipe: Pipeline, batch: list, conf, iou, device_type: str) -> dict | None:
    """Run one batch stage by stage; ``None`` if the quality gate rejects a frame."""
    has_windowing, roi_hooks, other_hooks = pipe._split_hooks()
    eff_iou = pipe.iou if iou is None else iou
    eff_conf = pipe.conf if conf is None else conf
    if isinstance(eff_conf, dict):
        eff_conf = min([*eff_conf.values(), pipe._default_scalar_conf()])

    _sync(device_type)
    t0 = time.perf_counter()
    images = []
    for image in batch:
        img, _, _, rejected = pipe._prepare_image(image, has_windowing, roi_hooks)
        if rejected:
            return None
        for hook in other_hooks:
            img = hook(img)
        images.append(img)
    # as Pipeline._call_batch: mixed output shapes (fixed_size=False) run as separate groups
    fixed = bool(getattr(pipe.pre, "fixed_size", False))
    if len(images) == 1:
        x, meta = pipe.pre(images[0], pipe.device)
        batches = [(x, [meta])]
    elif fixed or len({im.shape[:2] for im in images}) == 1:
        batches = [pipe.pre.pre_batch(images, pipe.device)]
    else:
        items = [pipe.pre(im, pipe.device) for im in images]
        groups: dict[tuple, list] = {}
        for pos, item in enumerate(items):
            groups.setdefault(_shape_key(item[0], pos), []).append(item)
        batches = [
            (g[0][0] if len(g) == 1 else _concat_batch([x for x, _ in g]), [m for _, m in g])
            for g in groups.values()
        ]
    _sync(device_type)
    t1 = time.perf_counter()
    raws = [pipe.model(x) for x, _ in batches]
    _sync(device_type)
    t2 = time.perf_counter()
    for raw, (_, metas) in zip(raws, batches):
        if len(images) == 1:
            pipe.post(raw, metas[0], eff_conf, eff_iou)
        else:
            pipe.post.post_batch(raw, metas, eff_conf, eff_iou)
    _sync(device_type)
    t3 = time.perf_counter()
    n = len(images)
    return {
        "pre": (t1 - t0) * 1000.0 / n,
        "model": (t2 - t1) * 1000.0 / n,
        "post": (t3 - t2) * 1000.0 / n,
    }


def profile_stages(
    detector: Any, images: Sequence[Any], conf=None, iou=None
) -> dict[str, float] | None:
    """Median per-stage ms over ``images``; ``None`` for detectors that aren't a ``Pipeline``."""
    if not isinstance(detector, Pipeline):
        return None
    device_type = _device_type(detector)
    rows = [_time_stages(detector, [im], conf, iou, device_type) for im in images]
    rows = [r for r in rows if r is not None]
    if not rows:
        return None
    return {k: float(np.median([r[k] for r in rows])) for k in _STAGES}


@dataclass
class BenchRow:
    """One (detector, batch size) measurement. Latencies are milliseconds per image."""

    name: str
    batch_size: int
    device: str
    runtime: str
    p50_ms: float
    p95_ms: float
    mean_ms: float
    fps: float
    pre_ms: float | None
    model_ms: float | None
    post_ms: float | None
    peak_rss_mib: float | None
    vram_mib: float | None


@dataclass
class BenchReport:
    rows: list[BenchRow]
    env: dict[str, str]
    runs: int
    warmup: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "env": self.env,
            "runs": self.runs,
            "warmup": self.warmup,
            "results": [asdict(r) for r in self.rows],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def to_markdown(self) -> str:
        def f(v: float | None) -> str:
            return "-" if v is None else f"{v:.2f}"

        lines = [f"- **{k}:** {v}" for k, v in self.env.items()]
        lines += [
            "",
            ("| name | device | runtime | batch | p50 (ms/img) | p95 | mean | FPS | pre | model "
            "| post | peak RSS (MiB) | VRAM (MiB) |"),
            "| --- | --- | --- |" + " ---: |" * 10,
        ]
        for r in self.rows:
            lines.append(
                f"| {r.name} | {r.device} | {r.runtime} | {r.batch_size} | {f(r.p50_ms)} "
                f"| {f(r.p95_ms)} | {f(r.mean_ms)} | {f(r.fps)} | {f(r.pre_ms)} "
                f"| {f(r.model_ms)} | {f(r.post_ms)} | {f(r.peak_rss_mib)} | {f(r.vram_mib)} |"
            )
        return "\n".join(lines) + "\n"


def _command(*args: str) -> str:
    try:
        done = subprocess.run(args, capture_output=True, text=True, timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def _cpu_name() -> str:
    if sys.platform == "darwin":
        name = _command("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string")
    elif sys.platform == "linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                rows = [ln.partition(":")[2].strip() for ln in fh if ln.startswith("model name")]
        except OSError:
            rows = []
        name = rows[0] if rows else ""
    else:
        name = ""
    return name or platform.processor() or platform.machine()


def _gpu_name() -> str:
    """The GPU's name, or "" if there is none that ODII can use."""
    if sys.platform == "darwin" and platform.machine() == "arm64":
        try:
            rows = json.loads(_command("/usr/sbin/system_profiler", "SPDisplaysDataType", "-json"))
            gpu = rows["SPDisplaysDataType"][0]
            return f"{gpu['sppci_model']}, {gpu['sppci_cores']} cores"
        except (ValueError, KeyError, IndexError, TypeError):
            return "Apple silicon"
    return _command("nvidia-smi", "--query-gpu=name", "--format=csv,noheader").replace("\n", ", ")


def _memory() -> str:
    try:
        size = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):  # Windows
        return "unknown"
    return f"{size / 1024**3:.0f} GB"


def collect_env() -> dict[str, str]:
    """The device and package versions behind a measurement. It leaves out the host's name."""
    from importlib.metadata import PackageNotFoundError, version

    mac = platform.mac_ver()[0]
    env = {
        "os": f"macOS {mac}" if mac else platform.platform(),
        "cpu": f"{_cpu_name()}, {os.cpu_count()} cores",
        "gpu": _gpu_name() or "none found",
        "memory": _memory(),
        "python": platform.python_version(),
    }
    for pkg in ("odii", "numpy", "torch", "onnxruntime"):
        try:
            env[pkg] = version("pyodii" if pkg == "odii" else pkg)
        except PackageNotFoundError:
            env[pkg] = "not installed"
    try:
        import cv2

        env["opencv"] = cv2.__version__
    except ImportError:
        env["opencv"] = "not installed"
    return env


def _runtime(detector: Any) -> str:
    model = getattr(detector, "model", None)
    if model is None:
        return type(detector).__name__
    if getattr(model, "is_torch", False):
        return f"torch-{getattr(model, 'dtype', 'fp32')}"
    return getattr(model, "runtime_name", "custom")


def bench(
    detector: Any,
    images: Any = None,
    batch_sizes: Sequence[int] = (1,),
    runs: int = 50,
    warmup: int = 5,
    conf=None,
    iou=None,
) -> BenchReport:
    """Profile one detector, or a ``{name: detector}`` mapping, on ``images``.

    ``images`` is a path / array or a list of them; without it a random 720x1280 frame
    is used, which produces few or no detections and so understates postprocessing.
    Stage timings (``pre``/``model``/``post``) are reported for ``Pipeline`` objects only.
    Peak RSS is the process high-water mark, so it never decreases between rows.
    """
    if runs < 1:
        raise ValueError(f"runs must be >= 1, got {runs}")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    if not batch_sizes or any(b < 1 for b in batch_sizes):
        raise ValueError(f"batch_sizes must be positive ints, got {batch_sizes!r}")
    if images is None:
        images = [np.random.default_rng(0).integers(0, 256, (720, 1280, 3), dtype=np.uint8)]
    elif not isinstance(images, (list, tuple)):
        images = [images]
    if not images:
        raise ValueError("images must not be empty")
    detectors = dict(detector) if isinstance(detector, Mapping) else {None: detector}
    call_kwargs: dict[str, Any] = {}
    if conf is not None:
        call_kwargs["conf"] = conf
    if iou is not None:
        call_kwargs["iou"] = iou

    rows: list[BenchRow] = []
    for name, det in detectors.items():
        label = name or getattr(det, "model_name", None) or type(det).__name__
        # decode once so file I/O stays out of the timings; per detector, as depth handling differs
        frames = [im if isinstance(im, np.ndarray) else _load_for(det, im) for im in images]
        device_type = _device_type(det)
        for batch_size in batch_sizes:

            def batch_at(i: int, size: int = batch_size, frames: list = frames) -> list:
                return [frames[(i * size + j) % len(frames)] for j in range(size)]

            def run(i: int, size: int = batch_size, det: Any = det) -> None:
                if size == 1:
                    det(batch_at(i)[0], **call_kwargs)
                else:
                    det(batch_at(i), batch_size=size, **call_kwargs)

            for i in range(warmup):
                run(i)
            torch = sys.modules.get("torch")
            if device_type == "cuda" and torch is not None and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            times = []
            for i in range(runs):
                _sync(device_type)
                t0 = time.perf_counter()
                run(i)
                _sync(device_type)
                times.append((time.perf_counter() - t0) * 1000.0 / batch_size)

            stages = None
            if isinstance(det, Pipeline):
                timed = [
                    _time_stages(det, batch_at(i), conf, iou, device_type) for i in range(runs)
                ]
                timed = [t for t in timed if t is not None]
                if timed:
                    stages = {k: float(np.median([t[k] for t in timed])) for k in _STAGES}

            mean_ms = float(np.mean(times))
            rows.append(
                BenchRow(
                    name=str(label),
                    batch_size=batch_size,
                    device=device_type,
                    runtime=_runtime(det),
                    p50_ms=float(np.percentile(times, 50)),
                    p95_ms=float(np.percentile(times, 95)),
                    mean_ms=mean_ms,
                    fps=1000.0 / mean_ms if mean_ms > 0 else 0.0,
                    pre_ms=stages["pre"] if stages else None,
                    model_ms=stages["model"] if stages else None,
                    post_ms=stages["post"] if stages else None,
                    peak_rss_mib=_peak_rss_mib(),
                    vram_mib=_vram_mib(device_type),
                )
            )
    return BenchReport(rows=rows, env=collect_env(), runs=runs, warmup=warmup)


__all__ = ["BenchReport", "BenchRow", "bench", "collect_env", "profile_stages"]
