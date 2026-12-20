"""ODII public API. Lazy: `import odii` does not import torch or any vendored model."""

_LAZY = {
    "load": "api",
    "list_models": "api",
    "register": "api",
    "Pipeline": "pipeline",
    "Detections": "detections",
    # legacy API (removed in M5 when yolo_model.py is replaced by the shim)
    "INFERENCE": "yolo_model",
    "load_yaml": "yolo_model",
    "plot_results": "plotting_utils",
    "load_classes": "plotting_utils",
}
__all__ = [k for k in _LAZY if k not in ("INFERENCE", "load_yaml", "plot_results", "load_classes")]


def __getattr__(name):
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
    raise AttributeError(f"module 'odii' has no attribute {name!r}")
