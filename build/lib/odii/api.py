from __future__ import annotations

from . import registry
from .registry import register


def load(name: str, weights=None, device: str = "auto", class_names=None, **kwargs):
    """Build a Pipeline for a registered model."""
    entry = registry.resolve(name)
    return entry.factory(weights=weights, device=device, class_names=class_names, **kwargs)


def list_models() -> list[dict]:
    return registry.list_models()


__all__ = ["list_models", "load", "register"]
