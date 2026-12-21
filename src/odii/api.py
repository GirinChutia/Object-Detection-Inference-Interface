from __future__ import annotations

from . import registry
from .registry import register


def load(
    name: str,
    weights=None,
    device: str = "auto",
    class_names=None,
    dtype: str | None = None,
    fixed_size: bool | None = None,
    pre_hooks=None,
    quality_gate=None,
    classes=None,
    exclude_classes=None,
    post_filters=None,
    **kwargs,
):
    """Build a Pipeline for a registered model."""
    entry = registry.resolve(name)
    if dtype is not None:
        kwargs["dtype"] = dtype
    if fixed_size is not None:
        kwargs["fixed_size"] = fixed_size
    pipeline = entry.factory(
        weights=weights,
        device=device,
        class_names=class_names,
        **kwargs,
    )
    if pre_hooks is not None:
        pipeline.pre_hooks = pre_hooks
    if quality_gate is not None:
        pipeline.quality_gate = quality_gate
    if classes is not None:
        pipeline.classes = list(classes)
    if exclude_classes is not None:
        pipeline.exclude_classes = list(exclude_classes)
    if post_filters is not None:
        pipeline.post_filters = tuple(post_filters)
    return pipeline


def list_models() -> list[dict]:
    return registry.list_models()


__all__ = ["list_models", "load", "register"]
