from __future__ import annotations

import sys


def set_num_threads(n: int) -> None:
    """Configure thread count for OpenCV and (if already imported) PyTorch."""
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError(f"num_threads must be a positive int, got {n!r}")
    import cv2

    cv2.setNumThreads(n)
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.set_num_threads(n)


def resolve_device(device: str = "auto"):
    """'auto' -> cuda -> mps -> cpu; any other torch device string is passed through."""
    import torch

    if device is None or (isinstance(device, str) and device == "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    try:
        resolved = torch.device(device)
    except (RuntimeError, TypeError) as e:
        raise ValueError(f"Invalid device {device!r}: {e}") from e
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            f"device={str(device)!r} needs an NVIDIA GPU and a CUDA build of PyTorch, and "
            "neither was found. Use 'auto', 'cpu' or 'mps'."
        )
    return resolved
