"""Tests for `odii setup` packaging metadata, dependency resolution, and CLI flow."""

from __future__ import annotations

import ast
import importlib.metadata as md
import io
import re
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name


@pytest.fixture(autouse=True)
def _no_notebook_env(monkeypatch):
    monkeypatch.delenv("JPY_PARENT_PID", raising=False)
    monkeypatch.delenv("MPLBACKEND", raising=False)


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
        "pyodii[onnx]",
        "pyodii[torch]",
        "pyodii[detr]",
        "pyodii[export]",
        "pyodii[eval]",
        "pyodii[supervision]",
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
    assert "pyodii[dev]" not in all_extra
    assert "pyodii[plot]" not in all_extra


def test_installed_metadata_provides_all_extra():
    raw_extras = md.distribution("pyodii").metadata.get_all("Provides-Extra") or []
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
    'pyodii[torch]; extra == "detr"',
    'transformers>=5.20,<6; extra == "detr"',
    'torch>=2.6; extra == "detr"',
    'hotcoco>=1.7,<2; extra == "eval"',
    'supervision>=0.20; extra == "supervision"',
    'pyodii[onnx]; extra == "all"',
    'pyodii[torch]; extra == "all"',
    'pyodii[detr]; extra == "all"',
    'pyodii[export]; extra == "all"',
    'pyodii[eval]; extra == "all"',
    'pyodii[supervision]; extra == "all"',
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
            raw_requires=['pyodii[stale]; extra == "detr"'],
            provides_extras={"detr"},
        )

    cyclic = resolve_extra_requirements(
        ["a"],
        raw_requires=[
            'pyodii[b]; extra == "a"',
            'pyodii[a]; extra == "b"',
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


class _TtyStringIO(io.StringIO):
    """In-memory text stream that reports `isatty() == True`."""

    def isatty(self) -> bool:
        return True


def _make_args(**overrides):
    defaults = {
        "onnx": False,
        "torch": False,
        "detr": False,
        "export": False,
        "eval": False,
        "supervision": False,
        "all": False,
        "check": False,
        "print": False,
        "yes": False,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _fake_installer(
    *,
    kind="pip",
    base_cmd=None,
    in_conda=False,
    externally_managed=False,
):
    from odii._setup import InstallerInfo

    if base_cmd is None:
        base_cmd = ["/venv/bin/python", "-m", "pip", "install"] if kind == "pip" else []
    return InstallerInfo(
        kind=kind,
        base_cmd=list(base_cmd),
        in_conda=in_conda,
        externally_managed=externally_managed,
    )


def _no_runner(*args, **kwargs):
    raise AssertionError(f"runner should not have been called: args={args}, kwargs={kwargs}")


class _FakeQuestion:
    def __init__(self, value, seen_kbi_msgs=None):
        self._value = value
        self._seen_kbi_msgs = seen_kbi_msgs

    def ask(self, *, kbi_msg: str = "\nCancelled by user\n"):
        if self._seen_kbi_msgs is not None:
            self._seen_kbi_msgs.append(kbi_msg)
        if isinstance(self._value, BaseException):
            raise self._value
        return self._value


def test_cli_setup_parser_flags_and_main_dispatch(monkeypatch):
    from odii import cli

    parser = cli.build_parser()
    parsed = parser.parse_args(
        ["setup", "--onnx", "--torch", "--detr", "--export", "--eval", "--supervision",
         "--all", "--check", "--print", "-y"]
    )
    assert parsed.cmd == "setup"
    assert parsed.onnx is True
    assert parsed.torch is True
    assert parsed.detr is True
    assert parsed.export is True
    assert parsed.eval is True
    assert parsed.supervision is True
    assert parsed.all is True
    assert parsed.check is True
    assert parsed.print is True
    assert parsed.yes is True

    called = {}

    def _fake_run_setup(args):
        called["cmd"] = args.cmd
        return 0

    import odii._setup as setup_mod

    monkeypatch.setattr(setup_mod, "run_setup", _fake_run_setup)
    assert cli.main(["setup", "--check"]) == 0
    assert called["cmd"] == "setup"


def test_run_setup_check_all_and_single_extra():
    from odii._setup import CHOICES, run_setup

    out = io.StringIO()
    err = io.StringIO()
    rc = run_setup(
        _make_args(check=True),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({"onnxruntime": "1.20.0"}),
        installer=_fake_installer(),
        runner=_no_runner,
        stdin=io.StringIO(),
        stdout=out,
        stderr=err,
    )
    assert rc == 0
    text = out.getvalue()
    for choice in CHOICES:
        assert choice.extra in text
    assert err.getvalue() == ""

    out_ok = io.StringIO()
    err_ok = io.StringIO()
    rc_ok = run_setup(
        _make_args(check=True, onnx=True),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({"onnxruntime": "1.20.0"}),
        installer=_fake_installer(),
        runner=_no_runner,
        stdin=io.StringIO(),
        stdout=out_ok,
        stderr=err_ok,
    )
    assert rc_ok == 0
    assert "onnx" in out_ok.getvalue()
    assert "supervision" not in out_ok.getvalue()

    out_miss = io.StringIO()
    err_miss = io.StringIO()
    rc_miss = run_setup(
        _make_args(check=True, onnx=True),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({}),
        installer=_fake_installer(),
        runner=_no_runner,
        stdin=io.StringIO(),
        stdout=out_miss,
        stderr=err_miss,
    )
    assert rc_miss == 1
    assert "not installed" in out_miss.getvalue()


def test_run_setup_invalid_flag_combos_and_all_override():
    from odii._setup import run_setup

    out = io.StringIO()
    err = io.StringIO()
    assert (
        run_setup(
            _make_args(print=True, check=True),
            raw_requires=_SAMPLE_REQUIRES,
            provides_extras=_SAMPLE_EXTRAS,
            installed_version=_make_lookup({}),
            installer=_fake_installer(),
            runner=_no_runner,
            stdin=io.StringIO(),
            stdout=out,
            stderr=err,
        )
        == 2
    )
    assert err.getvalue()

    out2 = io.StringIO()
    err2 = io.StringIO()
    assert (
        run_setup(
            _make_args(yes=True),
            raw_requires=_SAMPLE_REQUIRES,
            provides_extras=_SAMPLE_EXTRAS,
            installed_version=_make_lookup({}),
            installer=_fake_installer(),
            runner=_no_runner,
            stdin=io.StringIO(),
            stdout=out2,
            stderr=err2,
        )
        == 2
    )
    assert err2.getvalue()

    out3 = io.StringIO()
    err3 = io.StringIO()
    assert (
        run_setup(
            _make_args(all=True, onnx=True, print=True),
            raw_requires=_SAMPLE_REQUIRES,
            provides_extras=_SAMPLE_EXTRAS,
            installed_version=_make_lookup({}),
            installer=_fake_installer(),
            runner=_no_runner,
            stdin=io.StringIO(),
            stdout=out3,
            stderr=err3,
            platform_name="linux",
        )
        == 0
    )
    printed = out3.getvalue().strip()
    assert "\n" not in printed
    for pkg in ("hotcoco", "onnx", "onnxruntime", "supervision", "torch", "torchvision",
                "transformers"):
        assert pkg in printed


def test_run_setup_print_raw_single_line_and_satisfied_empty():
    from odii._setup import run_setup

    out = _TtyStringIO()
    err = io.StringIO()
    rc = run_setup(
        _make_args(onnx=True, print=True),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({}),
        installer=_fake_installer(),
        runner=_no_runner,
        stdin=io.StringIO(),
        stdout=out,
        stderr=err,
        platform_name="linux",
    )
    assert rc == 0
    assert out.getvalue() == "/venv/bin/python -m pip install 'onnxruntime>=1.16'\n"
    assert "\x1b[" not in out.getvalue()
    assert err.getvalue() == ""

    out_sat = io.StringIO()
    err_sat = io.StringIO()
    rc_sat = run_setup(
        _make_args(onnx=True, print=True),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({"onnxruntime": "1.20.0"}),
        installer=_fake_installer(),
        runner=_no_runner,
        stdin=io.StringIO(),
        stdout=out_sat,
        stderr=err_sat,
    )
    assert rc_sat == 0
    assert out_sat.getvalue() == ""


def test_run_setup_yes_streams_live_output():
    from odii._setup import run_setup

    calls = []

    def _runner(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return SimpleNamespace(returncode=0)

    out = io.StringIO()
    err = io.StringIO()
    rc = run_setup(
        _make_args(onnx=True, yes=True),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({}),
        installer=_fake_installer(),
        runner=_runner,
        stdin=io.StringIO(),
        stdout=out,
        stderr=err,
    )
    assert rc == 0
    assert len(calls) == 1
    cmd, kwargs = calls[0]
    assert cmd == ["/venv/bin/python", "-m", "pip", "install", "onnxruntime>=1.16"]
    assert kwargs.get("check") is False
    assert "capture_output" not in kwargs


@pytest.mark.parametrize("raw_input", ["\n", "none\n", "0\n"])
def test_run_setup_interactive_empty_and_none_exit_zero(raw_input):
    from odii._setup import run_setup

    out = _TtyStringIO()
    err = io.StringIO()
    rc = run_setup(
        _make_args(),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({}),
        installer=_fake_installer(),
        runner=_no_runner,
        stdin=_TtyStringIO(raw_input),
        stdout=out,
        stderr=err,
    )
    assert rc == 0
    assert "no changes" in out.getvalue().lower()


def test_run_setup_interactive_invalid_then_decline_and_accept_recheck():
    from odii._setup import run_setup

    out_dec = _TtyStringIO()
    err_dec = io.StringIO()
    rc_dec = run_setup(
        _make_args(),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({}),
        installer=_fake_installer(),
        runner=_no_runner,
        stdin=_TtyStringIO("99\n1,4\nn\n"),
        stdout=out_dec,
        stderr=err_dec,
        platform_name="linux",
    )
    assert rc_dec == 0
    text_dec = out_dec.getvalue()
    assert "Unknown selection" in text_dec
    assert "/venv/bin/python -m pip install 'onnx>=1.15' 'onnxruntime>=1.16'" in text_dec

    state = {}
    calls = []

    def _runner(cmd, **kwargs):
        calls.append((cmd, kwargs))
        state["onnx"] = "1.16.0"
        state["onnxruntime"] = "1.20.0"
        return SimpleNamespace(returncode=0)

    out_ok = _TtyStringIO()
    err_ok = io.StringIO()
    rc_ok = run_setup(
        _make_args(),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=lambda pkg: state.get(canonicalize_name(pkg)),
        installer=_fake_installer(),
        runner=_runner,
        stdin=_TtyStringIO("1,4\ny\n"),
        stdout=out_ok,
        stderr=err_ok,
        platform_name="linux",
    )
    assert rc_ok == 0
    assert len(calls) == 1
    assert calls[0][0] == [
        "/venv/bin/python",
        "-m",
        "pip",
        "install",
        "onnx>=1.15",
        "onnxruntime>=1.16",
    ]
    assert "capture_output" not in calls[0][1]
    post_install = out_ok.getvalue().split("Will run:", 1)[1]
    assert "installed" in post_install
    assert "not installed" not in post_install
    assert "onnx" in post_install
    assert "export" in post_install


@pytest.mark.parametrize("raw_input", ["", "1\n"])
def test_run_setup_interactive_eof_cancels_cleanly(raw_input):
    from odii._setup import run_setup

    out = _TtyStringIO()
    err = io.StringIO()
    rc = run_setup(
        _make_args(),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({}),
        installer=_fake_installer(),
        runner=_no_runner,
        stdin=_TtyStringIO(raw_input),
        stdout=out,
        stderr=err,
    )
    assert rc == 0
    assert "cancel" in (out.getvalue() + err.getvalue()).lower()


def test_run_setup_questionary_adapters_and_fallback(monkeypatch):
    import questionary

    from odii._setup import run_setup

    captured_confirm = {}
    seen_kbi_msgs = []

    def _run_with_q(select_res, confirm_res, *, in_conda=False, runner=_no_runner):
        captured_confirm.clear()
        seen_kbi_msgs.clear()

        def _fake_checkbox(*args, **kwargs):
            return _FakeQuestion(select_res, seen_kbi_msgs)

        def _fake_confirm(message, default=True, **kwargs):
            captured_confirm["message"] = message
            captured_confirm["default"] = default
            return _FakeQuestion(confirm_res, seen_kbi_msgs)

        monkeypatch.setattr(questionary, "checkbox", _fake_checkbox)
        monkeypatch.setattr(questionary, "confirm", _fake_confirm)
        fake_in = _TtyStringIO()
        fake_out = _TtyStringIO()
        fake_err = io.StringIO()
        monkeypatch.setattr(sys, "stdin", fake_in)
        monkeypatch.setattr(sys, "stdout", fake_out)
        rc = run_setup(
            _make_args(),
            raw_requires=_SAMPLE_REQUIRES,
            provides_extras=_SAMPLE_EXTRAS,
            installed_version=_make_lookup({}),
            installer=_fake_installer(in_conda=in_conda),
            runner=runner,
            stderr=fake_err,
        )
        return rc, fake_out.getvalue(), fake_err.getvalue()

    calls = []

    def _ok_runner(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=0)

    rc, _, _ = _run_with_q(["onnx"], True, in_conda=False, runner=_ok_runner)
    assert rc == 0
    assert captured_confirm["default"] is True
    assert seen_kbi_msgs == ["", ""]
    assert calls == [["/venv/bin/python", "-m", "pip", "install", "onnxruntime>=1.16"]]

    rc_empty, out_empty, _ = _run_with_q([], True)
    assert rc_empty == 0
    assert "no changes" in out_empty.lower()

    rc_ctrlc_sel, _, err_ctrlc_sel = _run_with_q(None, True)
    assert rc_ctrlc_sel == 130
    assert "cancel" in err_ctrlc_sel.lower()

    rc_ctrlc_conf, _, err_ctrlc_conf = _run_with_q(["onnx"], None)
    assert rc_ctrlc_conf == 130
    assert "cancel" in err_ctrlc_conf.lower()

    rc_conda, out_conda, _ = _run_with_q(["onnx"], False, in_conda=True)
    assert rc_conda == 0
    assert captured_confirm["default"] is False
    assert "conda" in out_conda.lower()

    # Fallback when questionary raises OSError on console setup.
    monkeypatch.setattr(
        questionary,
        "checkbox",
        lambda *a, **kw: _FakeQuestion(OSError("no console")),
    )
    monkeypatch.setattr(
        questionary,
        "confirm",
        lambda *a, **kw: _FakeQuestion(OSError("no console")),
    )
    monkeypatch.setattr(sys, "stdin", _TtyStringIO("1\nn\n"))
    fb_out = _TtyStringIO()
    monkeypatch.setattr(sys, "stdout", fb_out)
    rc_fb = run_setup(
        _make_args(),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({}),
        installer=_fake_installer(),
        runner=_no_runner,
        stderr=io.StringIO(),
    )
    assert rc_fb == 0
    assert "cancelled" in fb_out.getvalue().lower()

    # EOFError from questionary must cancel cleanly instead of falling back to text menu.
    monkeypatch.setattr(
        questionary,
        "checkbox",
        lambda *a, **kw: _FakeQuestion(EOFError()),
    )
    monkeypatch.setattr(sys, "stdin", _TtyStringIO("1\nn\n"))
    eof_out = _TtyStringIO()
    eof_err = io.StringIO()
    monkeypatch.setattr(sys, "stdout", eof_out)
    rc_eof = run_setup(
        _make_args(),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({}),
        installer=_fake_installer(),
        runner=_no_runner,
        stderr=eof_err,
    )
    assert rc_eof == 0
    assert "cancel" in eof_err.getvalue().lower()
    assert "Select options" not in eof_out.getvalue()
    assert "Select options" not in eof_err.getvalue()


def test_run_setup_questionary_skipped_for_interactive_print_and_piped_stdout(monkeypatch):
    import questionary

    from odii._setup import run_setup

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("questionary must not be called when --print or stdout is non-TTY")

    monkeypatch.setattr(questionary, "checkbox", _fail_if_called)
    monkeypatch.setattr(questionary, "confirm", _fail_if_called)

    # Interactive --print with real TTY stdin/stdout: questionary skipped, stdout is raw command.
    monkeypatch.setattr(sys, "stdin", _TtyStringIO("1\n"))
    print_out = _TtyStringIO()
    print_err = io.StringIO()
    monkeypatch.setattr(sys, "stdout", print_out)
    rc_print = run_setup(
        _make_args(print=True),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({}),
        installer=_fake_installer(),
        runner=_no_runner,
        stderr=print_err,
        platform_name="linux",
    )
    assert rc_print == 0
    assert print_out.getvalue() == "/venv/bin/python -m pip install 'onnxruntime>=1.16'\n"
    assert "Select options" in print_err.getvalue()

    # Piped (non-TTY) stdout with TTY stdin: questionary skipped, falls back to text prompts.
    monkeypatch.setattr(sys, "stdin", _TtyStringIO("1\nn\n"))
    piped_out = io.StringIO()
    piped_err = io.StringIO()
    monkeypatch.setattr(sys, "stdout", piped_out)
    rc_piped = run_setup(
        _make_args(),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({}),
        installer=_fake_installer(),
        runner=_no_runner,
        stderr=piped_err,
        platform_name="linux",
    )
    assert rc_piped == 0
    assert "cancelled" in piped_out.getvalue().lower()


def test_run_setup_non_tty_paths():
    from odii._setup import run_setup

    out = io.StringIO()
    err = io.StringIO()
    rc = run_setup(
        _make_args(),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({}),
        installer=_fake_installer(),
        runner=_no_runner,
        stdin=io.StringIO(),
        stdout=out,
        stderr=err,
    )
    assert rc == 2
    assert "--onnx" in err.getvalue()
    assert "--all" in err.getvalue()

    out2 = io.StringIO()
    err2 = io.StringIO()
    rc2 = run_setup(
        _make_args(onnx=True),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({}),
        installer=_fake_installer(),
        runner=_no_runner,
        stdin=io.StringIO(),
        stdout=out2,
        stderr=err2,
        platform_name="linux",
    )
    assert rc2 == 2
    assert "/venv/bin/python -m pip install 'onnxruntime>=1.16'" in err2.getvalue()
    assert "pass --yes to install" in err2.getvalue()


def test_run_setup_conda_default_no_and_yes_warns():
    from odii._setup import run_setup

    out = _TtyStringIO()
    err = io.StringIO()
    rc = run_setup(
        _make_args(onnx=True),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({}),
        installer=_fake_installer(in_conda=True),
        runner=_no_runner,
        stdin=_TtyStringIO("\n"),
        stdout=out,
        stderr=err,
    )
    assert rc == 0
    assert "conda" in out.getvalue().lower()
    assert "[y/N]" in out.getvalue()

    calls = []
    out_y = io.StringIO()
    err_y = io.StringIO()
    rc_y = run_setup(
        _make_args(onnx=True, yes=True),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({}),
        installer=_fake_installer(in_conda=True),
        runner=lambda cmd, **kw: (calls.append(cmd), SimpleNamespace(returncode=0))[1],
        stdin=io.StringIO(),
        stdout=out_y,
        stderr=err_y,
    )
    assert rc_y == 0
    assert len(calls) == 1
    assert "conda" in (out_y.getvalue() + err_y.getvalue()).lower()


def test_run_setup_pep668_and_missing_installer():
    from odii._setup import run_setup

    # --check still succeeds under PEP 668.
    out_chk = io.StringIO()
    err_chk = io.StringIO()
    assert (
        run_setup(
            _make_args(check=True),
            raw_requires=_SAMPLE_REQUIRES,
            provides_extras=_SAMPLE_EXTRAS,
            installed_version=_make_lookup({}),
            installer=_fake_installer(externally_managed=True),
            runner=_no_runner,
            stdin=io.StringIO(),
            stdout=out_chk,
            stderr=err_chk,
        )
        == 0
    )

    out_pep = io.StringIO()
    err_pep = io.StringIO()
    rc_pep = run_setup(
        _make_args(onnx=True, yes=True),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({}),
        installer=_fake_installer(externally_managed=True),
        runner=_no_runner,
        stdin=io.StringIO(),
        stdout=out_pep,
        stderr=err_pep,
    )
    assert rc_pep == 2
    assert "python3 -m venv .venv" in err_pep.getvalue()
    assert "--break-system-packages" not in (out_pep.getvalue() + err_pep.getvalue())

    # Missing installer returns 2 and lists required packages (both install and --print).
    for extra_args in ({"onnx": True, "yes": True}, {"onnx": True, "print": True}):
        out_none = io.StringIO()
        err_none = io.StringIO()
        rc_none = run_setup(
            _make_args(**extra_args),
            raw_requires=_SAMPLE_REQUIRES,
            provides_extras=_SAMPLE_EXTRAS,
            installed_version=_make_lookup({}),
            installer=_fake_installer(kind="none"),
            runner=_no_runner,
            stdin=io.StringIO(),
            stdout=out_none,
            stderr=err_none,
        )
        assert rc_none == 2
        assert "onnxruntime>=1.16" in err_none.getvalue()
        assert out_none.getvalue() == ""


def test_run_setup_pytorch_note_and_export_runtime_hint():
    from odii._setup import run_setup

    out_pt = io.StringIO()
    err_pt = io.StringIO()
    rc_pt = run_setup(
        _make_args(torch=True, print=True),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({}),
        installer=_fake_installer(),
        runner=_no_runner,
        stdin=io.StringIO(),
        stdout=out_pt,
        stderr=err_pt,
        platform_name="linux",
    )
    assert rc_pt == 0
    note = err_pt.getvalue()
    assert "pytorch.org" in note
    assert "torch" in note
    assert "torchvision" in note
    assert out_pt.getvalue().strip() == (
        "/venv/bin/python -m pip install 'torch>=2.1' 'torchvision>=0.16'"
    )

    out_exp = io.StringIO()
    err_exp = io.StringIO()
    rc_exp = run_setup(
        _make_args(export=True, print=True),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({}),
        installer=_fake_installer(),
        runner=_no_runner,
        stdin=io.StringIO(),
        stdout=out_exp,
        stderr=err_exp,
        platform_name="linux",
    )
    assert rc_exp == 0
    assert "torch" in err_exp.getvalue().lower()
    assert out_exp.getvalue().strip() == (
        "/venv/bin/python -m pip install 'onnx>=1.15' 'onnxruntime>=1.16'"
    )


def test_run_setup_runtime_hint_distinguishes_export_pytorch_and_eval_runtime():
    from odii._setup import run_setup

    onnx_only = _make_lookup({"onnxruntime": "1.20.0"})

    # --export when only onnx is installed still needs a PyTorch option.
    err_exp_onnx = io.StringIO()
    rc = run_setup(
        _make_args(export=True, print=True),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=onnx_only,
        installer=_fake_installer(),
        runner=_no_runner,
        stdin=io.StringIO(),
        stdout=io.StringIO(),
        stderr=err_exp_onnx,
        platform_name="linux",
    )
    assert rc == 0
    hint_exp_onnx = err_exp_onnx.getvalue()
    assert "PyTorch" in hint_exp_onnx
    assert "--torch" in hint_exp_onnx
    assert "--detr" in hint_exp_onnx

    # --onnx --export when neither torch nor detr is installed still hints about PyTorch.
    err_onnx_exp = io.StringIO()
    rc = run_setup(
        _make_args(onnx=True, export=True, print=True),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=_make_lookup({}),
        installer=_fake_installer(),
        runner=_no_runner,
        stdin=io.StringIO(),
        stdout=io.StringIO(),
        stderr=err_onnx_exp,
        platform_name="linux",
    )
    assert rc == 0
    assert "PyTorch" in err_onnx_exp.getvalue()
    assert "eval" not in err_onnx_exp.getvalue().lower()

    # --export --eval when onnx is installed hints only about export/PyTorch, not eval.
    err_exp_eval = io.StringIO()
    rc = run_setup(
        _make_args(export=True, eval=True, print=True),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=onnx_only,
        installer=_fake_installer(),
        runner=_no_runner,
        stdin=io.StringIO(),
        stdout=io.StringIO(),
        stderr=err_exp_eval,
        platform_name="linux",
    )
    assert rc == 0
    hint_exp_eval = err_exp_eval.getvalue()
    assert "export" in hint_exp_eval.lower()
    assert "PyTorch" in hint_exp_eval
    assert "eval" not in hint_exp_eval.lower()

    # Selecting torch or detr with export suppresses the export runtime hint.
    for extra_flag in ("torch", "detr"):
        err_suppressed = io.StringIO()
        rc = run_setup(
            _make_args(export=True, print=True, **{extra_flag: True}),
            raw_requires=_SAMPLE_REQUIRES,
            provides_extras=_SAMPLE_EXTRAS,
            installed_version=_make_lookup({}),
            installer=_fake_installer(),
            runner=_no_runner,
            stdin=io.StringIO(),
            stdout=io.StringIO(),
            stderr=err_suppressed,
            platform_name="linux",
        )
        assert rc == 0
        assert "no runtime was added" not in err_suppressed.getvalue()

    # eval with onnx already installed emits no runtime hint.
    err_eval_ok = io.StringIO()
    rc = run_setup(
        _make_args(eval=True, print=True),
        raw_requires=_SAMPLE_REQUIRES,
        provides_extras=_SAMPLE_EXTRAS,
        installed_version=onnx_only,
        installer=_fake_installer(),
        runner=_no_runner,
        stdin=io.StringIO(),
        stdout=io.StringIO(),
        stderr=err_eval_ok,
        platform_name="linux",
    )
    assert rc == 0
    assert err_eval_ok.getvalue() == ""


def test_run_setup_runner_errors_and_metadata_error(monkeypatch):
    from odii._setup import run_setup

    assert (
        run_setup(
            _make_args(onnx=True, yes=True),
            raw_requires=_SAMPLE_REQUIRES,
            provides_extras=_SAMPLE_EXTRAS,
            installed_version=_make_lookup({}),
            installer=_fake_installer(),
            runner=lambda cmd, **kw: SimpleNamespace(returncode=5),
            stdin=io.StringIO(),
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        == 5
    )

    def _oserror(cmd, **kw):
        raise OSError("boom")

    err_os = io.StringIO()
    assert (
        run_setup(
            _make_args(onnx=True, yes=True),
            raw_requires=_SAMPLE_REQUIRES,
            provides_extras=_SAMPLE_EXTRAS,
            installed_version=_make_lookup({}),
            installer=_fake_installer(),
            runner=_oserror,
            stdin=io.StringIO(),
            stdout=io.StringIO(),
            stderr=err_os,
        )
        == 2
    )
    assert "boom" in err_os.getvalue()

    def _kbint(cmd, **kw):
        raise KeyboardInterrupt()

    err_kb = io.StringIO()
    assert (
        run_setup(
            _make_args(onnx=True, yes=True),
            raw_requires=_SAMPLE_REQUIRES,
            provides_extras=_SAMPLE_EXTRAS,
            installed_version=_make_lookup({}),
            installer=_fake_installer(),
            runner=_kbint,
            stdin=io.StringIO(),
            stdout=io.StringIO(),
            stderr=err_kb,
        )
        == 130
    )
    assert "incomplete" in err_kb.getvalue().lower()

    def _raise_missing(name: str):
        raise md.PackageNotFoundError(name)

    monkeypatch.setattr(md, "distribution", _raise_missing)
    err_meta = io.StringIO()
    assert (
        run_setup(
            _make_args(check=True),
            installer=_fake_installer(),
            runner=_no_runner,
            stdin=io.StringIO(),
            stdout=io.StringIO(),
            stderr=err_meta,
        )
        == 2
    )
    assert err_meta.getvalue().startswith("error:")


def test_api_missing_dep_hints_mention_odii_setup(monkeypatch):
    from odii import api

    def _missing_transformers(**kwargs):
        raise ModuleNotFoundError("No module named 'transformers'", name="transformers")

    def _missing_torch(**kwargs):
        raise ModuleNotFoundError("No module named 'torch'", name="torch")

    fake_detr = types.SimpleNamespace(factory=_missing_transformers, default_thresholds={})
    fake_yolo = types.SimpleNamespace(factory=_missing_torch, default_thresholds={})

    monkeypatch.setattr(
        api.registry, "resolve", lambda name: fake_detr if name == "detr" else fake_yolo
    )

    with pytest.raises(ImportError) as exc_detr:
        api.load("detr")
    assert 'pip install "pyodii[detr]"' in str(exc_detr.value)
    assert "odii setup" in str(exc_detr.value)

    with pytest.raises(ImportError) as exc_torch:
        api.load("yolo")
    assert 'pip install "pyodii[torch]"' in str(exc_torch.value)
    assert "odii setup" in str(exc_torch.value)


@pytest.mark.parametrize("cli_args", [["setup", "--check"], ["setup", "--onnx", "--print"]])
def test_setup_cli_subprocess_never_imports_torch(cli_args):
    code = (
        "import sys; "
        "from odii.cli import main; "
        f"rc = main({cli_args!r}); "
        "assert rc == 0, f'unexpected rc={rc}'; "
        "assert 'torch' not in sys.modules, 'torch was imported'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
