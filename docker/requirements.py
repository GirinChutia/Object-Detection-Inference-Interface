"""Print the requirements of an ODII Docker image, from pyproject.toml.

The images differ from `pip install pyodii[...]` in two ways: OpenCV is the headless build,
which needs no system libraries, and with CUDA, ONNX Runtime is the GPU package.

    python docker/requirements.py pyproject.toml --accel cpu --extra onnx
"""

from __future__ import annotations

import argparse
import re

import tomllib

# OpenCV 5 isn't covered by the parity baselines
OPENCV = "opencv-python-headless>=4.8,<5"


def requirements(project: dict, extras: list[str], accel: str) -> list[str]:
    optional = project["optional-dependencies"]
    pkg_name = project["name"]
    own_re = re.compile(rf"{re.escape(pkg_name)}\[(.+)\]")
    found: dict[str, None] = {}  # ordered, without repeats

    def add(spec: str) -> None:
        own = own_re.fullmatch(spec)
        if own:
            for extra in own.group(1).split(","):
                for inner in optional[extra.strip()]:
                    add(inner)
            return
        name = re.match(r"[A-Za-z0-9._-]+", spec).group(0).lower()
        if name == "opencv-python":
            spec = OPENCV
        elif name == "onnxruntime" and accel != "cpu":
            spec = spec.replace("onnxruntime", "onnxruntime-gpu[cuda,cudnn]", 1)
        found[spec] = None

    for spec in project["dependencies"]:
        add(spec)
    for extra in extras:
        add(f"{pkg_name}[{extra}]")
    return list(found)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pyproject")
    parser.add_argument("--accel", choices=("cpu", "cu130"), required=True)
    parser.add_argument("--extra", action="append", default=[])
    args = parser.parse_args()
    with open(args.pyproject, "rb") as f:
        project = tomllib.load(f)["project"]
    print("\n".join(requirements(project, args.extra, args.accel)))


if __name__ == "__main__":
    main()
