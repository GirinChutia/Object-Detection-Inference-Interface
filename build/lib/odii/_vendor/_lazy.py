"""Lazy stand-ins for training-only third-party imports in vendored code.

The vendored inference path never touches these; the proxies import the real module
only if some training/plotting helper is actually called, and then fail with a clear message.
"""

import importlib


class LazyModule:
    def __init__(self, name):
        self.__dict__["_name"] = name
        self.__dict__["_mod"] = None

    def _load(self):
        if self._mod is None:
            try:
                self.__dict__["_mod"] = importlib.import_module(self._name)
            except ImportError as e:
                raise ImportError(
                    f"'{self._name}' is not installed. It is only needed by training/plotting "
                    f"helpers in vendored code, not for inference."
                ) from e
        return self._mod

    def __getattr__(self, item):
        return getattr(self._load(), item)


def lazy_attr(module, attr):
    def call(*a, **kw):
        return getattr(importlib.import_module(module), attr)(*a, **kw)

    call.__name__ = attr
    return call
