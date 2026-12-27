"""Thin adapter over hotcoco: COCO metrics, per-class AP, TIDE and bootstrap compare.

The rest of ``odii.eval`` talks to this module only, so the metric library can change
without touching the report code. hotcoco is imported lazily, here and only here.
"""

from __future__ import annotations

import contextlib
import io
import math
from typing import Any

_METRIC_KEYS = ("AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl")
_INSTALL_HINT = 'evaluation needs hotcoco; install with `pip install "pyodii[eval]"`'


def _hotcoco() -> Any:
    try:
        import hotcoco
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc
    return hotcoco


def _finite(value: Any) -> float | None:
    if value is None:
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _defined(value: Any) -> float | None:
    """hotcoco reports an undefined metric as -1; that becomes None."""
    f = _finite(value)
    return None if f is None or f < 0 else f


def evaluate(gt: dict, predictions: list[dict]) -> Any:
    """Run COCO bbox evaluation. ``summarize`` prints, so stdout is silenced here."""
    hc = _hotcoco()
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = hc.COCO(gt)
        coco_dt = coco_gt.load_res(predictions)
        ev = hc.COCOeval(coco_gt, coco_dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return ev


def metrics(ev: Any) -> dict[str, float | None]:
    raw = ev.get_results()
    return {key: _defined(raw.get(key)) for key in _METRIC_KEYS}


def per_class_ap(ev: Any) -> dict[str, float | None]:
    """AP per category name. Categories with no ground truth are absent."""
    with contextlib.redirect_stdout(io.StringIO()):
        per_class = ev.results(per_class=True)["per_class"]
    return {str(name): _defined(ap) for name, ap in per_class.items()}


def tide_errors(ev: Any) -> dict[str, Any]:
    with contextlib.redirect_stdout(io.StringIO()):
        raw = ev.tide_errors()
    return {
        "delta_ap": {str(k): _finite(v) for k, v in raw["delta_ap"].items()},
        "counts": {str(k): int(v) for k, v in raw["counts"].items()},
    }


def compare(
    gt: dict,
    predictions_a: list[dict],
    predictions_b: list[dict],
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Compare two prediction sets on one ground truth. Deltas are ``b - a``.

    Metrics that are undefined on either side come back as None, not 0.0.
    """
    hc = _hotcoco()
    ev_a = evaluate(gt, predictions_a)
    ev_b = evaluate(gt, predictions_b)
    with contextlib.redirect_stdout(io.StringIO()):
        raw = hc.compare(ev_a, ev_b, n_bootstrap=n_bootstrap, seed=seed)
    base = metrics(ev_a)
    cand = metrics(ev_b)
    deltas: dict[str, float | None] = {}
    ci: dict[str, dict[str, float | None] | None] | None = None if raw["ci"] is None else {}
    for key in _METRIC_KEYS:
        defined = base[key] is not None and cand[key] is not None
        deltas[key] = _finite(raw["deltas"][key]) if defined else None
        if ci is not None:
            entry = raw["ci"][key]
            ci[key] = (
                {
                    "lower": _finite(entry["lower"]),
                    "upper": _finite(entry["upper"]),
                    "prob_positive": _finite(entry["prob_positive"]),
                }
                if defined
                else None
            )
    return {"baseline": base, "candidate": cand, "deltas": deltas, "ci": ci}
