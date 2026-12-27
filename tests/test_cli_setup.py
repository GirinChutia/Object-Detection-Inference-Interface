"""Tests for `odii setup` packaging metadata, dependency resolution, and CLI flow."""

from __future__ import annotations

import ast
import importlib.metadata as md
import re
from pathlib import Path

from packaging.utils import canonicalize_name


def _extract_toml_str_list(section: str, key: str) -> list[str]:
    match = re.search(rf"^{re.escape(key)}\s*=\s*", section, flags=re.MULTILINE)
    assert match is not None, f"Missing {key} in pyproject.toml"
    rest = section[match.end() :]
    depth = 0
    in_str = False
    in_comment = False
    escaped = False
    for idx, ch in enumerate(rest):
        if in_comment:
            if ch == "\n":
                in_comment = False
            continue
        if escaped:
            escaped = False
            continue
        if in_str:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == "#":
            in_comment = True
        elif ch == '"':
            in_str = True
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return ast.literal_eval(rest[: idx + 1])
    raise AssertionError(f"Unterminated list for {key}")


def test_pyproject_all_extra_and_cli_deps():
    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    text = pyproject_path.read_text(encoding="utf-8")

    expected_all = [
        "odii[onnx]",
        "odii[torch]",
        "odii[detr]",
        "odii[export]",
        "odii[eval]",
        "odii[supervision]",
    ]

    try:
        import tomllib  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        project_sec = text.split("[project]", 1)[1].split("\n[", 1)[0]
        deps = _extract_toml_str_list(project_sec, "dependencies")
        opt_sec = text.split("[project.optional-dependencies]", 1)[1].split("\n[", 1)[0]
        all_extra = _extract_toml_str_list(opt_sec, "all")
    else:
        data = tomllib.loads(text)
        deps = data["project"]["dependencies"]
        all_extra = data["project"]["optional-dependencies"]["all"]

    assert not any(d.startswith("torch") for d in deps)
    assert "rich>=13" in deps
    assert "questionary>=2" in deps
    assert all_extra == expected_all
    assert "odii[dev]" not in all_extra
    assert "odii[plot]" not in all_extra


def test_installed_metadata_provides_all_extra():
    raw_extras = md.distribution("odii").metadata.get_all("Provides-Extra") or []
    extras = [canonicalize_name(extra) for extra in raw_extras]
    assert "all" in extras
