"""Read the structure of a PyTorch checkpoint without PyTorch and without running its code.

A checkpoint is a pickle, and unpickling normally calls whatever functions the file names.
Here every name resolves to a harmless stand-in, and tensors become their shapes, so any
file can be examined, including one that needs ``trust=True`` to load.
"""

from __future__ import annotations

import collections
import pickle
import zipfile
from pathlib import Path
from typing import Any

_LEGACY_MAGIC = 0x1950A86A20F9469CFC6C
_MAX_PICKLE_BYTES = 32 * 1024 * 1024


class _PickleTooLarge(ValueError):
    pass


class _LimitedReader:
    """Wrap a binary stream and refuse reads past ``limit`` bytes."""

    def __init__(self, stream, limit: int | None = None):
        self._stream = stream
        self._limit = _MAX_PICKLE_BYTES if limit is None else limit
        self._remaining = self._limit

    def _charge(self, data: bytes) -> bytes:
        self._remaining -= len(data)
        if self._remaining < 0:
            raise _PickleTooLarge(f"Checkpoint metadata exceeds {self._limit} bytes.")
        return data

    def read(self, n: int = -1) -> bytes:
        limit = self._remaining + 1
        data = self._stream.read(limit if n is None or n < 0 else min(n, limit))
        return self._charge(data)

    def readline(self, n: int = -1) -> bytes:
        limit = self._remaining + 1
        data = self._stream.readline(limit if n is None or n < 0 else min(n, limit))
        return self._charge(data)


class TensorShape:
    """Stands in for a tensor."""

    def __init__(self, shape):
        self.shape = tuple(int(n) for n in shape)


class Unknown:
    """Stands in for every other object. It stores what the file gives it and runs nothing."""

    origin = ""

    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return Unknown()

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update({k: v for k, v in state.items() if isinstance(k, str)})

    # list, dict and set subclasses are filled through these
    def __setitem__(self, key, value):
        pass

    def append(self, item):
        pass

    def extend(self, items):
        pass

    def add(self, item):
        pass


def _tensor(_storage=None, _offset=0, size=(), *_):
    return TensorShape(size)


def _first(value=None, *_):
    return value


def _from_type(func=None, _type=None, args=(), *_):
    return func(*args) if func is _tensor else Unknown()


_SAFE = {
    ("collections", "OrderedDict"): collections.OrderedDict,
    ("typing", "OrderedDict"): collections.OrderedDict,
    ("torch._utils", "_rebuild_tensor"): _tensor,
    ("torch._utils", "_rebuild_tensor_v2"): _tensor,
    ("torch._utils", "_rebuild_tensor_v3"): _tensor,
    ("torch._utils", "_rebuild_parameter"): _first,
    ("torch._utils", "_rebuild_parameter_with_state"): _first,
    ("torch._tensor", "_rebuild_from_type_v2"): _from_type,
}


class _Reader(pickle.Unpickler):
    def __init__(self, file, modules: set[str]):
        super().__init__(file, encoding="latin-1")
        self._modules = modules
        self._stand_ins: dict[tuple[str, str], type] = {}

    def find_class(self, module, name):
        self._modules.add(module)
        key = (module, name)
        if key in _SAFE:
            return _SAFE[key]
        if key not in self._stand_ins:
            self._stand_ins[key] = type("Unknown", (Unknown,), {"origin": f"{module}.{name}"})
        return self._stand_ins[key]

    def persistent_load(self, pid):
        return None


def peek(path: str | Path) -> tuple[Any, set[str]]:
    """Return the checkpoint's top-level object and the Python modules that it names.

    Raises ValueError if the file isn't a PyTorch checkpoint.
    """
    path = Path(path)
    modules: set[str] = set()
    try:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                inner = [z for z in archive.infolist() if z.filename.split("/")[-1] == "data.pkl"]
                if not inner:
                    raise ValueError("no data.pkl")
                if inner[0].file_size > _MAX_PICKLE_BYTES:
                    raise _PickleTooLarge(
                        f"Checkpoint metadata exceeds {_MAX_PICKLE_BYTES} bytes."
                    )
                with archive.open(inner[0]) as file:
                    return _Reader(_LimitedReader(file, _MAX_PICKLE_BYTES), modules).load(), modules
        with path.open("rb") as file:  # the format from before PyTorch 1.6
            limited = _LimitedReader(file, _MAX_PICKLE_BYTES)
            if _Reader(limited, set()).load() != _LEGACY_MAGIC:
                raise ValueError("not a PyTorch file")
            for _ in range(2):  # protocol number and system details
                _Reader(limited, set()).load()
            return _Reader(limited, modules).load(), modules
    except (OSError, _PickleTooLarge):
        raise
    except Exception as exc:  # a damaged pickle can raise almost anything
        raise ValueError(f"{path.name} is not a PyTorch checkpoint, or it is damaged.") from exc
