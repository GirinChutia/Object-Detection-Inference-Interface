from __future__ import annotations

import difflib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

_REGISTRY: dict[str, ModelEntry] = {}
_ALIASES: dict[str, str] = {}
_entry_points_loaded = False


@dataclass
class ModelEntry:
    name: str
    factory: Callable[..., Any]
    metadata: dict = field(default_factory=dict)
    aliases: tuple[str, ...] = ()


def register(name: str, factory: Callable[..., Any], aliases=(), **metadata) -> None:
    """Register `factory(weights=..., device=..., class_names=..., **kw) -> Pipeline`."""
    _REGISTRY[name] = ModelEntry(name, factory, metadata, tuple(aliases))
    for a in aliases:
        _ALIASES[a] = name


def unregister(name: str) -> None:
    entry = _REGISTRY.pop(name, None)
    if entry:
        for a in entry.aliases:
            _ALIASES.pop(a, None)


def _load_builtins() -> None:
    from .models import _catalog  # noqa: F401  (registers built-ins; factories import lazily)


def _load_entry_points() -> None:
    _load_builtins()
    global _entry_points_loaded
    if _entry_points_loaded:
        return
    _entry_points_loaded = True
    from importlib.metadata import entry_points

    for ep in entry_points(group="odii.models"):
        try:
            obj = ep.load()
            if callable(obj) and ep.name not in _REGISTRY:
                register(ep.name, obj)
        except Exception as e:  # noqa: BLE001  # a broken add-on must not break odii
            import warnings

            warnings.warn(f"Could not load odii.models entry point {ep.name!r}: {e}")


def resolve(name: str) -> ModelEntry:
    _load_entry_points()
    key = name.lower()
    key = _ALIASES.get(key, key)
    if key in _REGISTRY:
        return _REGISTRY[key]
    known = sorted(_REGISTRY)
    close = difflib.get_close_matches(name, known + sorted(_ALIASES), n=3)
    hint = f" Did you mean: {', '.join(close)}?" if close else ""
    raise KeyError(f"Unknown model {name!r}.{hint} Available: {', '.join(known) or '(none)'}")


def list_models() -> list[dict]:
    _load_entry_points()
    return [{"name": e.name, **e.metadata} for _, e in sorted(_REGISTRY.items())]
