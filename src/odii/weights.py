from __future__ import annotations

import contextlib
import hashlib
import importlib
import io
import pickle
import sys
import zipfile
from pathlib import Path


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute hex SHA-256 of a file using streaming reads (torch-free)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def _protobuf_fields(buf: memoryview):
    """``(number, value)`` of each length-delimited field of a protobuf message."""
    i = 0

    def varint() -> int:
        nonlocal i
        value = shift = 0
        while True:
            byte = buf[i]
            i += 1
            value |= (byte & 0x7F) << shift
            if byte < 0x80:
                return value
            shift += 7

    while i < len(buf):
        key = varint()
        number, wire = key >> 3, key & 7
        if wire == 0:
            varint()
        elif wire == 1:
            i += 8
        elif wire == 5:
            i += 4
        elif wire == 2:
            size = varint()
            if i + size > len(buf):
                raise ValueError("truncated protobuf")
            yield number, buf[i : i + size]
            i += size
        else:
            raise ValueError("not a protobuf message")


def _onnx_external_files(data: bytes) -> list[str]:
    """The files that an ONNX model keeps tensors in, read without the ``onnx`` package."""
    found: set[str] = set()

    def tensor(buf):
        for number, value in _protobuf_fields(buf):
            if number == 13:  # TensorProto.external_data, a key and a value
                entry = {k: bytes(v).decode() for k, v in _protobuf_fields(value)}
                if entry.get(1) == "location":
                    found.add(entry[2])

    def attribute(buf):
        for number, value in _protobuf_fields(buf):
            if number in (5, 10):  # t, tensors
                tensor(value)
            elif number in (6, 11):  # g, graphs
                graph(value)

    def graph(buf):
        for number, value in _protobuf_fields(buf):
            if number == 5:  # initializer
                tensor(value)
            elif number == 1:  # node
                for field, inner in _protobuf_fields(value):
                    if field == 5:  # attribute
                        attribute(inner)

    for number, value in _protobuf_fields(memoryview(data)):
        if number == 7:  # ModelProto.graph
            graph(value)
    return sorted(found)


def model_sha256(path: str | Path) -> str:
    """The hash that identifies a model: of its file, and of any data an ONNX file keeps outside.

    Without external data this is the file's own SHA-256.
    """
    path = Path(path)
    sha = file_sha256(path)
    if path.suffix.lower() != ".onnx":
        return sha
    try:
        external = _onnx_external_files(path.read_bytes())
    except (IndexError, KeyError, ValueError):  # not ONNX, so loading it fails anyway
        return sha
    if not external:
        return sha
    parts = [sha] + [f"{name}:{file_sha256(path.parent / name)}" for name in external]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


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

    Needed to unpickle checkpoints that reference e.g. `models.yolo`.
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


#: SHA-256 of official downloads saved in PyTorch's old format, which newer PyTorch won't read in
#: safe mode. The content is fixed by the hash, so reading it normally is as safe as the download.
_OFFICIAL_LEGACY_FILES = frozenset({
    # torchvision fasterrcnn_resnet50_fpn_coco-258fb6c6.pth
    "258fb6c638b15964ddcdd1ae0748c5eef1be9e732750120cc857feed3faac384",
})


def load_checkpoint(
    path, aliases: dict[str, str] | None = None, trust: bool = False, safe_globals=()
):
    """torch.load on CPU.

    By default the file is read in PyTorch's safe mode (weights_only=True), which
    refuses pickled Python objects. Full-model pickles need
    ``trust=True``. Loading them runs code stored in the file, so only use it for
    files whose source you trust. ``safe_globals`` names the few classes a safe-mode
    file may contain, such as ``argparse.Namespace``.
    """
    import torch

    if not trust:
        allow = contextlib.nullcontext()
        if safe_globals and hasattr(torch.serialization, "safe_globals"):
            allow = torch.serialization.safe_globals(list(safe_globals))
        try:
            with allow:
                return torch.load(str(path), map_location="cpu", weights_only=True)
        except (pickle.UnpicklingError, RuntimeError) as exc:
            name = Path(path).name
            old_format = not zipfile.is_zipfile(path) and "zipfile format" in str(exc)
            if old_format:
                # hash and load the same bytes, so the file can't be swapped in between
                data = Path(path).read_bytes()
                if hashlib.sha256(data).hexdigest() in _OFFICIAL_LEGACY_FILES:
                    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
                raise ValueError(
                    f"{name} is saved in PyTorch's old format, which this PyTorch can't read in "
                    "safe mode. If you trust its source, pass trust=True to odii.load (or "
                    "--trust on the command line)."
                ) from exc
            if isinstance(exc, RuntimeError):
                raise
            raise ValueError(
                f"{name} contains pickled Python objects, or it is damaged. Loading it "
                "can run code stored in the file. If you trust its source, pass "
                "trust=True to odii.load (or --trust on the command line)."
            ) from exc

    ctx = module_aliases(aliases) if aliases else contextlib.nullcontext()
    with ctx:
        return torch.load(str(path), map_location="cpu", weights_only=False)
