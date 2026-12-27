import os
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _odii_cache_in_tmp(tmp_path, monkeypatch):
    """CoreML compiled models go to a per-test temporary directory, never ~/.cache/odii."""
    monkeypatch.setenv("ODII_CACHE_DIR", str(tmp_path / "odii-cache"))


@pytest.fixture(scope="session")
def weights_dir() -> Path:
    """Directory with COCO checkpoints; tests marked `weights` skip when unset."""
    d = os.environ.get("ODII_WEIGHTS_DIR")
    if not d or not Path(d).is_dir():
        pytest.skip("ODII_WEIGHTS_DIR not set")
    return Path(d)


def pytest_collection_modifyitems(config, items):
    if os.environ.get("ODII_WEIGHTS_DIR"):
        return
    skip = pytest.mark.skip(reason="ODII_WEIGHTS_DIR not set")
    for item in items:
        if "weights" in item.keywords:
            item.add_marker(skip)
