"""Export-only patches for RF-DETR and D-FINE in transformers.

Each patch is applied while ``torch.onnx.export`` runs and always undone afterwards.
Other models get a no-op context.
"""

from __future__ import annotations

import contextlib
import importlib
from collections.abc import Iterator
from typing import Any

_RFDETR = "transformers.models.rf_detr.modeling_rf_detr"
_DFINE = "transformers.models.d_fine.modeling_d_fine"


def export_patches(model_type: str | None, module: Any, size: tuple[int, int]):
    """Context manager with the export patch for an HF ``model_type`` (no-op if none).

    ``module`` is the copy that will be traced and ``size`` the (h, w) of the export input.
    """
    if model_type == "rf_detr":
        return _constant_position(module, size)
    if model_type == "d_fine":
        return _patched_attr(_DFINE, None, "build_2d_sinusoidal_position_embedding",
                             _sincos_float32)
    return contextlib.nullcontext()


def _version() -> str:
    import transformers

    return transformers.__version__


def _lookup(module_name: str, owner: str | None, attr: str):
    """(target, attr, original) of a patch point; RuntimeError if transformers lacks it."""
    where = f"{module_name}{'.' + owner if owner else ''}.{attr}"
    try:
        module = importlib.import_module(module_name)
        target = getattr(module, owner) if owner else module
        original = vars(target)[attr]
    except (ImportError, AttributeError, KeyError) as exc:
        raise RuntimeError(
            f"ODII cannot export this model: {where} is missing in transformers {_version()}. "
            "The export patch needs a supported transformers version (see pyodii[detr])."
        ) from exc
    return target, attr, original


@contextlib.contextmanager
def _patched_attr(module_name: str, owner: str | None, attr: str, replacement: Any) -> Iterator[None]:
    target, name, original = _lookup(module_name, owner, attr)
    setattr(target, name, replacement)
    try:
        yield
    finally:
        setattr(target, name, original)


@contextlib.contextmanager
def _constant_position(module: Any, size: tuple[int, int]) -> Iterator[None]:
    """RF-DETR: the position embedding for the export size, computed once as a constant.

    The antialiased bicubic resize has no ONNX operator. It runs here, eagerly and outside
    the trace, so the graph holds only its result. The export traces one input size.
    """
    import torch

    cls_owner, attr = "RfDetrDinov2Embeddings", "interpolate_pos_encoding"
    target, name, original = _lookup(_RFDETR, cls_owner, attr)
    h, w = int(size[0]), int(size[1])
    constants: dict[int, Any] = {}
    with torch.no_grad():
        for emb in module.modules():
            if not isinstance(emb, target):
                continue
            pos = emb.position_embeddings
            patches = (h // emb.patch_size) * (w // emb.patch_size)
            dummy = torch.zeros(1, patches + 1, pos.shape[-1], dtype=pos.dtype, device=pos.device)
            constants[id(emb)] = original(emb, dummy, h, w).detach()
    if not constants:
        raise RuntimeError(f"no {cls_owner} found to patch in transformers {_version()}")

    def interpolate_pos_encoding(self, embeddings, height, width):
        if id(self) in constants:
            return constants[id(self)]
        return original(self, embeddings, height, width)

    setattr(target, name, interpolate_pos_encoding)
    try:
        yield
    finally:
        setattr(target, name, original)
        constants.clear()


def _sincos_float32(height, width, embed_dim=256, temperature=10000.0, cls_token=False,
                    device=None, dtype=None):
    """D-FINE's 2D sinusoidal embedding with float32 frequencies (ONNX Runtime has no float64 sin)."""
    import torch

    if embed_dim % 4 != 0:
        raise ValueError(f"`embed_dim` must be divisible by 4, got {embed_dim}")
    pos_dim = embed_dim // 4
    omega = torch.arange(pos_dim, dtype=torch.float32, device=device) / pos_dim
    omega = 1.0 / temperature**omega
    grid_h = torch.arange(height, dtype=torch.float32, device=device)
    grid_w = torch.arange(width, dtype=torch.float32, device=device)
    grid_h, grid_w = torch.meshgrid(grid_h, grid_w, indexing="ij")
    emb_h = grid_h.flatten().outer(omega)
    emb_w = grid_w.flatten().outer(omega)
    pos = torch.cat([emb_h.sin(), emb_h.cos(), emb_w.sin(), emb_w.cos()], dim=1)
    if cls_token:
        pos = torch.cat([torch.zeros(1, embed_dim, device=device), pos], dim=0)
    return pos.to(dtype or torch.float32)
