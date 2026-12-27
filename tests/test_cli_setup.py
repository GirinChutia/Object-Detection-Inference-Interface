"""Tests for `odii setup` packaging metadata, dependency resolution, and CLI flow."""

from __future__ import annotations

import ast
import importlib.metadata as md
import re
import subprocess
import sys
from pathlib import Path

import pytest
from packaging.specifiers import SpecifierSet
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


_SAMPLE_EXTRAS = {
    "torch",
    "detr",
    "onnx",
    "export",
    "eval",
    "supervision",
    "all",
    "serve",
    "dev",
}

_SAMPLE_REQUIRES = [
    "numpy>=1.23",
    'tomli>=2; python_version >= "3.0"',
    'torch>=2.1; extra == "torch"',
    'torchvision>=0.16; extra == "torch"',
    'onnxruntime>=1.16; extra == "onnx"',
    'onnx>=1.15; extra == "export"',
    'onnxruntime>=1.16; extra == "export"',
    'odii[torch]; extra == "detr"',
    'transformers>=5.20,<6; extra == "detr"',
    'torch>=2.6; extra == "detr"',
    'hotcoco>=1.7,<2; extra == "eval"',
    'supervision>=0.20; extra == "supervision"',
    'odii[onnx]; extra == "all"',
    'odii[torch]; extra == "all"',
    'odii[detr]; extra == "all"',
    'odii[export]; extra == "all"',
    'odii[eval]; extra == "all"',
    'odii[supervision]; extra == "all"',
]


def _make_lookup(versions: dict[str, str]):
    normalized = {canonicalize_name(k): v for k, v in versions.items()}
    return lambda pkg: normalized.get(canonicalize_name(pkg))


def test_choices_labels_and_lazy_imports():
    from odii._setup import CHOICES

    assert [(c.extra, c.label) for c in CHOICES] == [
        ("onnx", "ONNX models and exported bundles"),
        ("torch", "YOLO, Faster R-CNN, and custom PyTorch models"),
        ("detr", "RF-DETR and D-FINE (includes PyTorch)"),
        ("export", "Export models to ONNX (also needs a PyTorch option)"),
        ("eval", "Measure accuracy / mAP (also needs a model runtime)"),
        ("supervision", "Supervision conversion (Detections.to_supervision)"),
    ]

    forbidden = [
        "torch",
        "torchvision",
        "onnxruntime",
        "onnx",
        "transformers",
        "hotcoco",
        "rich",
        "questionary",
    ]
    code = (
        "import sys, odii._setup; "
        f"loaded = [m for m in {forbidden!r} if m in sys.modules]; "
        "assert not loaded, loaded"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_resolve_detr_and_all_recursive_expansion():
    from odii._setup import resolve_extra_requirements

    detr = resolve_extra_requirements(
        ["detr"],
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
    )
    assert set(detr) == {"torch", "torchvision", "transformers"}
    assert detr["torch"].specifier == SpecifierSet(">=2.6")
    assert detr["torchvision"].specifier == SpecifierSet(">=0.16")
    assert detr["transformers"].specifier == SpecifierSet(">=5.20,<6")
    assert all(req.marker is None and ";" not in str(req) for req in detr.values())

    all_reqs = resolve_extra_requirements(
        ["all"],
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
    )
    assert set(all_reqs) == {
        "torch",
        "torchvision",
        "transformers",
        "onnx",
        "onnxruntime",
        "hotcoco",
        "supervision",
    }
    assert all_reqs["torch"].specifier == SpecifierSet(">=2.6")
    assert all(req.marker is None and ";" not in str(req) for req in all_reqs.values())


def test_resolve_merges_torch_and_detr_and_collapses_ge_floors():
    from odii._setup import resolve_extra_requirements

    merged = resolve_extra_requirements(
        ["torch", "detr"],
        raw_requires=_SAMPLE_REQUIRES + ['transformers>=5.21,<6; extra == "detr"'],
        provides_extras=_SAMPLE_EXTRAS,
    )
    assert merged["torch"].specifier == SpecifierSet(">=2.6")
    assert str(merged["torch"]) == "torch>=2.6"
    assert merged["transformers"].specifier == SpecifierSet(">=5.21,<6")
    assert str(merged["transformers"]) == "transformers<6,>=5.21"


def test_resolve_markers_with_python_version_and_excludes_base_markers():
    from odii._setup import resolve_extra_requirements

    raw = [
        'numpy>=1.23; python_version >= "3.10"',
        'transformers>=5.20,<6; (python_version >= "3.10") and extra == "detr"',
        'legacy-pkg>=1; (python_version < "3.0") and extra == "detr"',
        'torch>=2.6; extra == "detr"',
    ]
    resolved = resolve_extra_requirements(["detr"], raw_requires=raw, provides_extras={"detr"})
    assert set(resolved) == {"torch", "transformers"}
    for req in resolved.values():
        assert req.marker is None
        assert ";" not in str(req)


def test_resolve_metadata_errors_and_cycle_guard(monkeypatch):
    from odii._setup import SetupMetadataError, load_odii_metadata, resolve_extra_requirements

    with pytest.raises(SetupMetadataError, match="missing-extra"):
        resolve_extra_requirements(
            ["missing-extra"],
            raw_requires=_SAMPLE_REQUIRES,
            provides_extras=_SAMPLE_EXTRAS,
        )

    with pytest.raises(SetupMetadataError, match="stale"):
        resolve_extra_requirements(
            ["detr"],
            raw_requires=['odii[stale]; extra == "detr"'],
            provides_extras={"detr"},
        )

    cyclic = resolve_extra_requirements(
        ["a"],
        raw_requires=[
            'odii[b]; extra == "a"',
            'odii[a]; extra == "b"',
            'torch>=2.1; extra == "b"',
        ],
        provides_extras={"a", "b"},
    )
    assert set(cyclic) == {"torch"}

    def _raise_not_found(name: str):
        raise md.PackageNotFoundError(name)

    monkeypatch.setattr(md, "distribution", _raise_not_found)
    with pytest.raises(SetupMetadataError, match="odii"):
        load_odii_metadata()


def test_build_install_requirements_c1_cases_and_empty_extras():
    from odii._setup import build_install_requirements

    assert build_install_requirements(
        [],
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({}),
    ) == ([], False)

    # C1 case 1: outdated torch + present torchvision picking detr -> emit all 3, torch changes.
    reqs, torch_changes = build_install_requirements(
        ["detr"],
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({"torch": "2.4.0", "torchvision": "0.19.0"}),
    )
    assert reqs == ["torch>=2.6", "torchvision>=0.16", "transformers<6,>=5.20"]
    assert torch_changes is True
    assert all(";" not in r for r in reqs)

    # C1 case 2: CUDA torch satisfies floor, torchvision missing -> pin torch, torch unchanged.
    reqs, torch_changes = build_install_requirements(
        ["torch"],
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({"torch": "2.6.0+cu124"}),
    )
    assert reqs == ["torch==2.6.0+cu124", "torchvision>=0.16"]
    assert torch_changes is False

    # C1 case 3: CUDA torch + torchvision both satisfy floor -> nothing to install.
    reqs, torch_changes = build_install_requirements(
        ["torch"],
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({"torch": "2.6.0+cu124", "torchvision": "0.21.0"}),
    )
    assert reqs == []
    assert torch_changes is False


def test_build_install_requirements_cuda_detr_pin_and_outdated_cuda_upgrade():
    from odii._setup import build_install_requirements

    reqs, torch_changes = build_install_requirements(
        ["detr"],
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({"torch": "2.6.0+cu124", "torchvision": "0.21.0"}),
    )
    assert reqs == ["torch==2.6.0+cu124", "torchvision>=0.16", "transformers<6,>=5.20"]
    assert torch_changes is False

    reqs, torch_changes = build_install_requirements(
        ["detr"],
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({"torch": "2.4.0+cu121", "torchvision": "0.19.0"}),
    )
    assert reqs == ["torch>=2.6", "torchvision>=0.16", "transformers<6,>=5.20"]
    assert torch_changes is True


def test_onnxruntime_variants_i3_and_check_extra_status():
    from odii._setup import build_install_requirements, check_extra_status

    gpu_ok = _make_lookup({"onnxruntime-gpu": "1.20.0"})
    assert (
        check_extra_status(
            "onnx",
            raw_requires=_SAMPLE_REQUIRES,
            provides_extras=_SAMPLE_EXTRAS,
            installed_version=gpu_ok,
        )
        == "installed"
    )
    reqs, torch_changes = build_install_requirements(
        ["onnx", "export"],
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=gpu_ok,
    )
    assert reqs == ["onnx>=1.15"]
    assert torch_changes is False

    silicon_ok = _make_lookup({"onnxruntime-silicon": "1.18.0"})
    assert (
        check_extra_status(
            "onnx",
            raw_requires=_SAMPLE_REQUIRES,
            provides_extras=_SAMPLE_EXTRAS,
            installed_version=silicon_ok,
        )
        == "installed"
    )

    gpu_old = _make_lookup({"onnxruntime-gpu": "1.10.0"})
    assert (
        check_extra_status(
            "onnx",
            raw_requires=_SAMPLE_REQUIRES,
            provides_extras=_SAMPLE_EXTRAS,
            installed_version=gpu_old,
        )
        == "needs upgrade"
    )
    reqs, _ = build_install_requirements(
        ["onnx"],
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=gpu_old,
    )
    assert reqs == ["onnxruntime>=1.16"]

    # Missing onnx with outdated onnxruntime-gpu -> not installed (missing takes precedence).
    assert (
        check_extra_status(
            "export",
            raw_requires=_SAMPLE_REQUIRES,
            provides_extras=_SAMPLE_EXTRAS,
            installed_version=gpu_old,
        )
        == "not installed"
    )
    # Present onnx with outdated onnxruntime-gpu -> needs upgrade.
    assert (
        check_extra_status(
            "export",
            raw_requires=_SAMPLE_REQUIRES,
            provides_extras=_SAMPLE_EXTRAS,
            installed_version=_make_lookup({"onnx": "1.16.0", "onnxruntime-gpu": "1.10.0"}),
        )
        == "needs upgrade"
    )

    # Unparseable version string -> needs upgrade and not treated as satisfied.
    bad_ver = _make_lookup({"onnxruntime-gpu": "not-a-version"})
    assert (
        check_extra_status(
            "onnx",
            raw_requires=_SAMPLE_REQUIRES,
            provides_extras=_SAMPLE_EXTRAS,
            installed_version=bad_ver,
        )
        == "needs upgrade"
    )
    assert build_install_requirements(
        ["onnx"],
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=bad_ver,
    ) == (["onnxruntime>=1.16"], False)

    # Base onnxruntime satisfied -> empty install list for onnx alone.
    assert build_install_requirements(
        ["onnx"],
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({"onnxruntime": "1.20.0"}),
    ) == ([], False)


def test_check_extra_status_detr_and_empty_extra():
    from odii._setup import check_extra_status

    assert (
        check_extra_status(
            "detr",
            raw_requires=_SAMPLE_REQUIRES,
            provides_extras=_SAMPLE_EXTRAS,
            installed_version=_make_lookup(
                {"torch": "2.6.0+cu124", "torchvision": "0.21.0", "transformers": "5.20.0"}
            ),
        )
        == "installed"
    )
    assert (
        check_extra_status(
            "detr",
            raw_requires=_SAMPLE_REQUIRES,
            provides_extras=_SAMPLE_EXTRAS,
            installed_version=_make_lookup(
                {"torch": "2.4.0", "torchvision": "0.19.0", "transformers": "5.20.0"}
            ),
        )
        == "needs upgrade"
    )
    # Outdated torch + missing transformers -> not installed.
    assert (
        check_extra_status(
            "detr",
            raw_requires=_SAMPLE_REQUIRES,
            provides_extras=_SAMPLE_EXTRAS,
            installed_version=_make_lookup({"torch": "2.4.0", "torchvision": "0.19.0"}),
        )
        == "not installed"
    )
    assert (
        check_extra_status(
            "detr",
            raw_requires=_SAMPLE_REQUIRES,
            provides_extras=_SAMPLE_EXTRAS,
            installed_version=_make_lookup({}),
        )
        == "not installed"
    )
    # Empty extra must not report "installed".
    assert (
        check_extra_status(
            "serve",
            raw_requires=_SAMPLE_REQUIRES,
            provides_extras=_SAMPLE_EXTRAS,
            installed_version=_make_lookup({}),
        )
        == "not installed"
    )


def test_detect_installer_pip_uv_none_conda_and_pep668(tmp_path):
    from odii._setup import detect_installer

    base = tmp_path / "base"
    venv = tmp_path / "venv"
    stdlib = tmp_path / "stdlib"
    base.mkdir()
    venv.mkdir()
    stdlib.mkdir()
    (stdlib / "EXTERNALLY-MANAGED").write_text("", encoding="utf-8")

    # pip preferred over uv; outside venv with EXTERNALLY-MANAGED -> externally_managed=True.
    info = detect_installer(
        executable="/usr/bin/python3",
        find_spec=lambda name: object() if name == "pip" else None,
        which=lambda name: "/usr/local/bin/uv" if name == "uv" else None,
        env={},
        sys_prefix=str(base),
        base_prefix=str(base),
        stdlib_dir=stdlib,
    )
    assert info.kind == "pip"
    assert info.base_cmd == ["/usr/bin/python3", "-m", "pip", "install"]
    assert info.in_conda is False
    assert info.externally_managed is True

    # uv fallback when pip absent; inside venv -> externally_managed=False.
    info = detect_installer(
        executable="/venv/bin/python",
        find_spec=lambda name: None,
        which=lambda name: "/opt/bin/uv" if name == "uv" else None,
        env={},
        sys_prefix=str(venv),
        base_prefix=str(base),
        stdlib_dir=stdlib,
    )
    assert info.kind == "uv"
    assert info.base_cmd == ["/opt/bin/uv", "pip", "install", "--python", "/venv/bin/python"]
    assert info.in_conda is False
    assert info.externally_managed is False

    # Neither pip nor uv available.
    info = detect_installer(
        executable="/venv/bin/python",
        find_spec=lambda name: None,
        which=lambda name: None,
        env={},
        sys_prefix=str(venv),
        base_prefix=str(base),
        stdlib_dir=stdlib,
    )
    assert info.kind == "none"
    assert info.base_cmd == []

    # Conda via CONDA_PREFIX matching sys_prefix.
    conda_env = tmp_path / "conda_env"
    other_conda = tmp_path / "other_conda"
    conda_env.mkdir()
    other_conda.mkdir()
    info = detect_installer(
        executable=str(conda_env / "bin/python"),
        find_spec=lambda name: object(),
        which=lambda name: None,
        env={"CONDA_PREFIX": str(conda_env)},
        sys_prefix=str(conda_env),
        base_prefix=str(conda_env),
        stdlib_dir=tmp_path,
    )
    assert info.in_conda is True

    # CONDA_PREFIX pointing elsewhere does not mark unrelated venv as Conda.
    info = detect_installer(
        executable=str(venv / "bin/python"),
        find_spec=lambda name: object(),
        which=lambda name: None,
        env={"CONDA_PREFIX": str(other_conda)},
        sys_prefix=str(venv),
        base_prefix=str(base),
        stdlib_dir=stdlib,
    )
    assert info.in_conda is False

    # Conda via conda-meta directory without CONDA_PREFIX.
    (conda_env / "conda-meta").mkdir()
    info = detect_installer(
        executable=str(conda_env / "bin/python"),
        find_spec=lambda name: object(),
        which=lambda name: None,
        env={},
        sys_prefix=str(conda_env),
        base_prefix=str(conda_env),
        stdlib_dir=tmp_path,
    )
    assert info.in_conda is True


def test_format_command_posix_and_win32():
    from odii._setup import format_command

    cmd = [
        "C:\\Program Files\\Python 312\\python.exe",
        "-m",
        "pip",
        "install",
        "torch>=2.6",
        "transformers<6,>=5.20",
        "a|b&c^d",
        'quote"here',
        "C:\\trail dir\\",
    ]
    win = format_command(cmd, platform_name="win32")
    assert win == (
        '"C:\\Program Files\\Python 312\\python.exe" '
        "-m pip install "
        '"torch>=2.6" '
        '"transformers<6,>=5.20" '
        '"a|b&c^d" '
        '"quote\\"here" '
        '"C:\\trail dir\\\\"'
    )

    posix_cmd = ["/tmp/my venv/bin/python", "-m", "pip", "install", "torch>=2.6"]
    assert (
        format_command(posix_cmd, platform_name="linux")
        == "'/tmp/my venv/bin/python' -m pip install 'torch>=2.6'"
    )


def test_parse_selection_valid_and_invalid():
    from odii._setup import CHOICES, parse_selection

    all_extras = [c.extra for c in CHOICES]
    assert parse_selection("") == []
    assert parse_selection("   ") == []
    assert parse_selection("none") == []
    assert parse_selection("NONE") == []
    assert parse_selection("0") == []
    assert parse_selection("all") == all_extras
    assert parse_selection("ALL") == all_extras
    assert parse_selection("1,4") == ["onnx", "export"]
    assert parse_selection("2 5") == ["torch", "eval"]
    assert parse_selection("onnx,eval") == ["onnx", "eval"]
    assert parse_selection("4,1,4,ONNX") == ["onnx", "export"]

    for bad in ("99", "foo", "0,1", "none,onnx", "-1"):
        with pytest.raises(ValueError):
            parse_selection(bad)
