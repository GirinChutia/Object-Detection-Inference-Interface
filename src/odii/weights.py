from __future__ import annotations

import contextlib
import hashlib
import importlib
import sys
from pathlib import Path


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute hex SHA-256 of a file using streaming reads (torch-free)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def check_weights_path(path, expected_ext: str | tuple[str, ...], url: str | None = None) -> Path:
    exts = (expected_ext,) if isinstance(expected_ext, str) else tuple(expected_ext)
    hint = f" Download it from {url}." if url else ""
    if path is None:
        raise ValueError(f"`weights` is required (expected a {'/'.join(exts)} file).{hint}")
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Weights file not found: {p}.{hint}")
    if p.suffix.lower() not in exts:
        raise ValueError(f"Expected a {'/'.join(exts)} file, got {p.name!r}.{hint}")
    return p


@contextlib.contextmanager
def module_aliases(aliases: dict[str, str]):
    """Temporarily make `sys.modules[alias]` point at the vendored package `target`.

    Needed to unpickle checkpoints that reference e.g. `models.yolo` or `yolov6.*`.
    Importing `alias.sub` resolves through the aliased package's `__path__`.
    On exit every alias, and every `alias.*` module imported meanwhile, is removed
    or restored to what was there before, so a second model can load cleanly.
    """
    before = dict(sys.modules)
    try:
        for alias, target in aliases.items():
            sys.modules[alias] = importlib.import_module(target)
            prefix = target + "."
            for k in [k for k in sys.modules if k.startswith(prefix)]:
                sys.modules[alias + k[len(target):]] = sys.modules[k]
        yield
    finally:
        prefixes = tuple(a + "." for a in aliases)
        for k in list(sys.modules):
            if k in aliases or k.startswith(prefixes):
                if k in before:
                    sys.modules[k] = before[k]
                else:
                    del sys.modules[k]
        for k in aliases:
            if k in before:
                sys.modules[k] = before[k]


def load_checkpoint(path, aliases: dict[str, str] | None = None):
    """torch.load on CPU. weights_only=False is required for full-model pickles:
    loading executes pickled code, so only load checkpoints you trust."""
    import torch

    ctx = module_aliases(aliases) if aliases else contextlib.nullcontext()
    with ctx:
        return torch.load(str(path), map_location="cpu", weights_only=False)
