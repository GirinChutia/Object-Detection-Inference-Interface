"""ODII public API. Lazy: `import odii` does not import torch or any vendored model."""

_LAZY = {
    "load": "api",
    "list_models": "api",
    "register": "api",
    "Pipeline": "pipeline",
    "Detections": "detections",
    "Tracker": "tracking.tracker",
    "track": "tracking.run",
    "set_num_threads": "device",
    "diff": "eval.diff",
    "evaluate": "eval.accuracy",
    "evaluate_predictions": "eval.accuracy",
    "load_dataset": "eval.dataset",
    "export": "runtime.export",
    "shadow": "enhancers.shadow",
    "bench": "eval.bench",
    "tiled": "enhancers.tiled",
    "tta": "enhancers.tta",
    "ensemble": "enhancers.ensemble",
    "setup": "_setup",
    # deprecated 0.1.x API (thin wrappers, emit DeprecationWarning)
    "INFERENCE": "legacy",
    "load_yaml": "legacy",
    "plot_results": "legacy",
    "load_classes": "legacy",
}
__all__ = [k for k in _LAZY if k not in ("INFERENCE", "load_yaml", "plot_results", "load_classes")]


def __getattr__(name):
    if name in _LAZY:
        import importlib

        try:
            module = importlib.import_module(f".{_LAZY[name]}", __name__)
        except ImportError as e:
            from . import _opencv

            message = _opencv.explain(e)
            if message is None:
                raise
            raise ImportError(message) from e
        return getattr(module, name)
    if name == "__version__":
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("pyodii")
        except PackageNotFoundError:  # run from source without installing
            return "unknown"
    raise AttributeError(f"module 'odii' has no attribute {name!r}")
