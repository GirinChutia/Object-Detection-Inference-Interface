"""`odii.__version__` reports the installed version without heavy imports."""

import importlib.metadata as md
import subprocess
import sys

import odii


def test_version_matches_installed_metadata():
    assert odii.__version__ == md.version("pyodii")


def test_version_without_installed_metadata(monkeypatch):
    def missing(name):
        raise md.PackageNotFoundError(name)

    monkeypatch.setattr(md, "version", missing)
    assert odii.__version__ == "unknown"


def test_version_does_not_import_torch_or_opencv():
    code = (
        "import sys, odii; odii.__version__; "
        "assert not {'torch', 'cv2'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
