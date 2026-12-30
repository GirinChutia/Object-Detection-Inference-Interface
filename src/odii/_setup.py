"""Dependency resolution, status checks, and installer detection for `odii setup`."""

from __future__ import annotations

import copy
import importlib
import importlib.metadata as md
import importlib.util
import os
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, TextIO

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

_DIST_NAME = "pyodii"


class SetupMetadataError(RuntimeError):
    """Raised when ODII's installed package metadata is missing or stale."""


@dataclass(frozen=True)
class Choice:
    """Selectable optional dependency group shown by `odii setup`."""

    extra: str
    label: str


CHOICES: tuple[Choice, ...] = (
    Choice("onnx", "ONNX models and exported bundles"),
    Choice("torch", "YOLO, Faster R-CNN, and custom PyTorch models"),
    Choice("detr", "RF-DETR and D-FINE (includes PyTorch)"),
    Choice("export", "Export models to ONNX (also needs a PyTorch option)"),
    Choice("eval", "Measure accuracy / mAP (also needs a model runtime)"),
    Choice("supervision", "Supervision conversion (Detections.to_supervision)"),
)

ONNXRUNTIME_VARIANTS: tuple[str, ...] = (
    "onnxruntime",
    "onnxruntime-gpu",
    "onnxruntime-directml",
    "onnxruntime-silicon",
    "onnxruntime-openvino",
    "onnxruntime-qnn",
    "onnxruntime-rocm",
    "onnxruntime-training",
)


@dataclass(frozen=True)
class InstallerInfo:
    """Detected package installer and Python environment characteristics."""

    kind: Literal["pip", "uv", "none"]
    base_cmd: list[str]
    in_conda: bool
    externally_managed: bool


def load_odii_metadata() -> tuple[list[str], set[str]]:
    """Read raw requirements and canonicalized `Provides-Extra` names for ODII."""
    try:
        dist = md.distribution(_DIST_NAME)
    except md.PackageNotFoundError as exc:
        raise SetupMetadataError(
            f"Could not find installed package metadata for {_DIST_NAME!r}. "
            f"Reinstall ODII with: pip install {_DIST_NAME}"
        ) from exc

    raw_requires = list(dist.requires or [])
    raw_extras = dist.metadata.get_all("Provides-Extra") or []
    provides_extras = {canonicalize_name(extra) for extra in raw_extras}
    return raw_requires, provides_extras


def _merge_specifiers(existing: SpecifierSet, incoming: SpecifierSet) -> SpecifierSet:
    """Intersect two specifier sets, collapsing plain `>=` floors to the highest one."""
    best_ge_ver: Version | None = None
    best_ge_spec: str | None = None
    others: set[str] = set()

    for spec in (*existing, *incoming):
        if spec.operator == ">=":
            try:
                ver = Version(spec.version)
            except InvalidVersion:
                others.add(str(spec))
                continue
            if best_ge_ver is None or ver > best_ge_ver:
                best_ge_ver = ver
                best_ge_spec = str(spec)
        else:
            others.add(str(spec))

    parts = sorted(others)
    if best_ge_spec is not None:
        parts.append(best_ge_spec)
    return SpecifierSet(",".join(parts))


def _format_requirement_no_marker(req: Requirement) -> str:
    """Format a requirement without markers and verify no `;` remains."""
    clean = copy.copy(req)
    clean.marker = None
    formatted = str(clean)
    if ";" in formatted:
        raise SetupMetadataError(f"Unexpected marker remained in requirement: {formatted!r}")
    return formatted


def resolve_extra_requirements(
    extras: Sequence[str],
    *,
    raw_requires: Sequence[str] | None = None,
    provides_extras: Collection[str] | None = None,
) -> dict[str, Requirement]:
    """Resolve optional extras from metadata into merged, marker-free requirements."""
    if not extras and raw_requires is not None and provides_extras is not None:
        return {}

    if raw_requires is None or provides_extras is None:
        loaded_requires, loaded_extras = load_odii_metadata()
        if raw_requires is None:
            raw_requires = loaded_requires
        if provides_extras is None:
            provides_extras = loaded_extras

    known_extras = {canonicalize_name(extra) for extra in provides_extras}
    parsed = [Requirement(raw) for raw in raw_requires]
    resolved: dict[str, Requirement] = {}
    visited: set[str] = set()

    def _validate_extra(extra_name: str) -> str:
        canon = canonicalize_name(extra_name)
        if canon not in known_extras:
            raise SetupMetadataError(
                f"Unknown or stale extra {extra_name!r} in installed {_DIST_NAME!r} metadata. "
                f"Reinstall ODII with: pip install --force-reinstall {_DIST_NAME}"
            )
        return canon

    def _expand(extra_name: str) -> None:
        canon_extra = _validate_extra(extra_name)
        if canon_extra in visited:
            return
        visited.add(canon_extra)

        for req in parsed:
            if req.marker is None:
                continue
            # Skip base requirements (including python/platform-gated base deps).
            if req.marker.evaluate({"extra": ""}):
                continue
            if not req.marker.evaluate({"extra": canon_extra}):
                continue

            pkg_name = canonicalize_name(req.name)
            if pkg_name == _DIST_NAME:
                for sub_extra in req.extras:
                    _expand(sub_extra)
                continue

            clean = copy.copy(req)
            clean.name = pkg_name
            clean.marker = None
            if ";" in str(clean):
                raise SetupMetadataError(
                    f"Unexpected marker remained in requirement: {str(clean)!r}"
                )

            if pkg_name in resolved:
                existing = resolved[pkg_name]
                existing.specifier = _merge_specifiers(existing.specifier, clean.specifier)
                existing.extras = existing.extras | clean.extras
                if existing.url is None and clean.url is not None:
                    existing.url = clean.url
            else:
                resolved[pkg_name] = clean

    for extra in extras:
        _expand(extra)

    return dict(sorted(resolved.items()))


def _default_installed_version(package: str) -> str | None:
    try:
        return md.version(package)
    except md.PackageNotFoundError:
        return None


def _version_satisfies(spec: SpecifierSet, version_str: str) -> bool:
    try:
        Version(version_str)
    except InvalidVersion:
        return False
    return spec.contains(version_str, prereleases=True)


def _check_onnxruntime(
    spec: SpecifierSet,
    lookup: Callable[[str], str | None],
) -> tuple[bool, bool, bool]:
    """Return `(any_present, any_satisfied, non_base_satisfied)` across onnxruntime variants."""
    any_present = False
    any_satisfied = False
    non_base_satisfied = False

    for variant in ONNXRUNTIME_VARIANTS:
        ver = lookup(variant)
        if ver is None:
            continue
        any_present = True
        if _version_satisfies(spec, ver):
            any_satisfied = True
            if variant != "onnxruntime":
                non_base_satisfied = True

    return any_present, any_satisfied, non_base_satisfied


def check_extra_status(
    extra: str,
    *,
    raw_requires: Sequence[str] | None = None,
    provides_extras: Collection[str] | None = None,
    installed_version: Callable[[str], str | None] | None = None,
) -> Literal["installed", "needs upgrade", "not installed"]:
    """Report whether an extra is installed, needs upgrade, or is not installed.

    Returns `"not installed"` if the resolved requirement set is empty or any required
    package (or all `ONNXRUNTIME_VARIANTS` for `onnxruntime`) is absent. Returns
    `"needs upgrade"` when every required package is installed and at least one fails
    its specifier or has an unparseable version string. Returns `"installed"` only when
    the resolved requirement set is non-empty and every requirement is satisfied.
    """
    resolved = resolve_extra_requirements(
        [extra],
        raw_requires=raw_requires,
        provides_extras=provides_extras,
    )
    if not resolved:
        return "not installed"

    lookup = installed_version if installed_version is not None else _default_installed_version
    any_missing = False
    any_outdated = False

    for pkg_name, req in resolved.items():
        if pkg_name == "onnxruntime":
            any_present, any_satisfied, _ = _check_onnxruntime(req.specifier, lookup)
            if not any_present:
                any_missing = True
            elif not any_satisfied:
                any_outdated = True
            continue

        ver = lookup(pkg_name)
        if ver is None:
            any_missing = True
        elif not _version_satisfies(req.specifier, ver):
            any_outdated = True

    if any_missing:
        return "not installed"
    if any_outdated:
        return "needs upgrade"
    return "installed"


def build_install_requirements(
    extras: Sequence[str],
    *,
    raw_requires: Sequence[str] | None = None,
    provides_extras: Collection[str] | None = None,
    installed_version: Callable[[str], str | None] | None = None,
) -> tuple[list[str], bool]:
    """Build the full requirement list to install and report whether `torch` will change."""
    if not extras:
        return ([], False)

    resolved = resolve_extra_requirements(
        extras,
        raw_requires=raw_requires,
        provides_extras=provides_extras,
    )
    if not resolved:
        return ([], False)

    lookup = installed_version if installed_version is not None else _default_installed_version
    all_satisfied = True
    torch_version: str | None = None
    torch_satisfied = False
    non_base_ort_satisfied = False

    for pkg_name, req in resolved.items():
        if pkg_name == "onnxruntime":
            _, ort_ok, non_base_ok = _check_onnxruntime(req.specifier, lookup)
            non_base_ort_satisfied = non_base_ok
            if not ort_ok:
                all_satisfied = False
            continue

        ver = lookup(pkg_name)
        ok = ver is not None and _version_satisfies(req.specifier, ver)
        if pkg_name == "torch":
            torch_version = ver
            torch_satisfied = ok
        if not ok:
            all_satisfied = False

    if all_satisfied:
        return ([], False)

    to_install: list[str] = []
    torch_will_change = False

    for pkg_name in sorted(resolved):
        req = resolved[pkg_name]
        if pkg_name == "onnxruntime" and non_base_ort_satisfied:
            continue
        if pkg_name == "torch":
            if torch_satisfied and torch_version is not None:
                pinned = f"torch=={torch_version}"
                if ";" in pinned:
                    raise SetupMetadataError(
                        f"Unexpected marker remained in requirement: {pinned!r}"
                    )
                to_install.append(pinned)
            else:
                to_install.append(_format_requirement_no_marker(req))
                torch_will_change = True
            continue
        to_install.append(_format_requirement_no_marker(req))

    return (to_install, torch_will_change)


def detect_installer(
    *,
    executable: str = sys.executable,
    find_spec: Callable[[str], object] = importlib.util.find_spec,
    which: Callable[[str], str | None] = shutil.which,
    env: Mapping[str, str] = os.environ,
    sys_prefix: str = sys.prefix,
    base_prefix: str = sys.base_prefix,
    stdlib_dir: str | Path | None = None,
) -> InstallerInfo:
    """Detect whether `pip` or `uv` is available and whether Conda / PEP 668 apply."""
    if find_spec("pip") is not None:
        kind: Literal["pip", "uv", "none"] = "pip"
        base_cmd = [executable, "-m", "pip", "install"]
    elif (uv_path := which("uv")) is not None:
        kind = "uv"
        base_cmd = [uv_path, "pip", "install", "--python", executable]
    else:
        kind = "none"
        base_cmd = []

    prefix_path = Path(sys_prefix).resolve()
    conda_prefix = env.get("CONDA_PREFIX")
    in_conda = (
        bool(conda_prefix) and Path(conda_prefix).resolve() == prefix_path
    ) or (prefix_path / "conda-meta").is_dir()

    resolved_stdlib = (
        Path(stdlib_dir) if stdlib_dir is not None else Path(sysconfig.get_path("stdlib"))
    )
    externally_managed = (
        prefix_path == Path(base_prefix).resolve()
        and (resolved_stdlib / "EXTERNALLY-MANAGED").is_file()
    )

    return InstallerInfo(
        kind=kind,
        base_cmd=base_cmd,
        in_conda=in_conda,
        externally_managed=externally_managed,
    )


def _quote_win32_arg(arg: str) -> str:
    """Quote a single argument for `cmd.exe` when it contains whitespace or metacharacters."""
    if arg and not any(ch.isspace() or ch in '<>|&^"' for ch in arg):
        return arg

    out: list[str] = ['"']
    backslashes = 0
    for ch in arg:
        if ch == "\\":
            backslashes += 1
        elif ch == '"':
            out.append("\\" * (backslashes * 2 + 1))
            out.append('"')
            backslashes = 0
        else:
            if backslashes:
                out.append("\\" * backslashes)
                backslashes = 0
            out.append(ch)
    if backslashes:
        out.append("\\" * (backslashes * 2))
    out.append('"')
    return "".join(out)


def format_command(cmd: Sequence[str], *, platform_name: str | None = None) -> str:
    """Format a command line for copy-paste on POSIX or Windows `cmd.exe`."""
    effective_platform = platform_name if platform_name is not None else sys.platform
    if effective_platform == "win32":
        return " ".join(_quote_win32_arg(arg) for arg in cmd)
    return shlex.join(cmd)


def parse_selection(text: str, choices: Sequence[Choice] = CHOICES) -> list[str]:
    """Parse numeric or named extra selections into deduplicated extras in catalog order."""
    stripped = text.strip()
    if stripped == "" or stripped.lower() in {"none", "0"}:
        return []

    catalog = [choice.extra for choice in choices]
    if stripped.lower() == "all":
        return list(catalog)

    by_index = {str(idx): choice.extra for idx, choice in enumerate(choices, start=1)}
    by_name = {choice.extra.lower(): choice.extra for choice in choices}
    tokens = [tok for tok in re.split(r"[\s,]+", stripped) if tok]
    selected: set[str] = set()

    for tok in tokens:
        low = tok.lower()
        if low in {"none", "0"}:
            raise ValueError(f"Cannot combine {tok!r} with other selections.")
        if low == "all":
            selected.update(catalog)
        elif tok in by_index:
            selected.add(by_index[tok])
        elif low in by_name:
            selected.add(by_name[low])
        else:
            raise ValueError(
                f"Unknown selection {tok!r}. Enter numbers 1-{len(choices)}, "
                "extra names, 'all', or 'none'."
            )

    return [extra for extra in catalog if extra in selected]


_STATUS_STYLES: dict[str, str] = {
    "installed": "green",
    "needs upgrade": "yellow",
    "not installed": "red",
}
_RUNTIME_EXTRAS: tuple[str, ...] = ("onnx", "torch", "detr")


def _in_notebook(env: Mapping[str, str] = os.environ) -> bool:
    """Return whether this process was started from a notebook kernel."""
    return bool(env.get("JPY_PARENT_PID")) or "inline" in env.get("MPLBACKEND", "")


def _notebook_hint() -> str:
    """Short instructions shown instead of interactive menus in a notebook."""
    names = ", ".join(choice.extra for choice in CHOICES)
    return (
        "Interactive menus don't work in a notebook.\n"
        'Run odii.setup("export") in a Python cell, or `!odii setup --export`.\n'
        f"Other names are the extras: {names}, or all.\n"
    )


def _is_tty(stream: TextIO) -> bool:
    isatty = getattr(stream, "isatty", None)
    return bool(isatty and isatty())


def _prompt_line(prompt: str, stdin: TextIO, stdout: TextIO) -> str:
    """Read one line from `stdin` without calling `input()`, raising `EOFError` on EOF."""
    stdout.write(prompt)
    flush = getattr(stdout, "flush", None)
    if flush is not None:
        flush()
    line = stdin.readline()
    if line == "":
        raise EOFError
    return line.rstrip("\r\n")


def _console_fallback_errors() -> tuple[type[BaseException], ...]:
    errors: list[type[BaseException]] = [OSError]
    if sys.platform == "win32":
        try:
            from prompt_toolkit.output.win32 import NoConsoleScreenBufferError
        except ImportError:
            return tuple(errors)
        errors.append(NoConsoleScreenBufferError)
    return tuple(errors)


def _make_console(stream: TextIO) -> Any:
    from rich.console import Console

    no_color = bool(os.environ.get("NO_COLOR")) or not _is_tty(stream)
    return Console(file=stream, highlight=False, no_color=no_color)


def _render_status_table(rows: Sequence[tuple[Choice, str]], stdout: TextIO) -> None:
    from rich.table import Table

    table = Table(show_header=True, header_style="bold")
    table.add_column("Extra", no_wrap=True)
    table.add_column("What it adds")
    table.add_column("Status", no_wrap=True)

    for choice, status in rows:
        style = _STATUS_STYLES.get(status, "")
        badge = f"[{style}]{status}[/{style}]" if style else status
        table.add_row(choice.extra, choice.label, badge)

    _make_console(stdout).print(table)


def _render_interactive_header(stdout: TextIO) -> None:
    from rich.panel import Panel

    _make_console(stdout).print(
        Panel.fit("ODII setup: choose optional runtimes and tools", border_style="cyan")
    )


def _questionary_select(rows: Sequence[tuple[Choice, str]]) -> list[str]:
    import questionary

    q_choices = [
        questionary.Choice(
            title=f"{choice.extra:<11} {choice.label} [{status}]",
            value=choice.extra,
        )
        for choice, status in rows
    ]
    result = questionary.checkbox(
        "Select optional groups to install (Space to toggle, Enter to confirm):",
        choices=q_choices,
    ).ask(kbi_msg="")
    if result is None:
        raise KeyboardInterrupt
    selected = set(result)
    return [choice.extra for choice, _ in rows if choice.extra in selected]


def _questionary_confirm(question: str, default: bool) -> bool:
    import questionary

    result = questionary.confirm(question, default=default).ask(kbi_msg="")
    if result is None:
        raise KeyboardInterrupt
    return bool(result)


def _text_select(rows: Sequence[tuple[Choice, str]], stdin: TextIO, stdout: TextIO) -> list[str]:
    choices = [choice for choice, _ in rows]
    stdout.writelines(
        f"  {idx}. {choice.extra:<11} {choice.label} [{status}]\n"
        for idx, (choice, status) in enumerate(rows, start=1)
    )
    while True:
        raw = _prompt_line(
            "Select options (e.g. 1,4, names, all, or Enter for none): ",
            stdin,
            stdout,
        )
        try:
            return parse_selection(raw, choices=choices)
        except ValueError as exc:
            stdout.write(f"{exc}\n")


def _text_confirm(question: str, default: bool, stdin: TextIO, stdout: TextIO) -> bool:
    suffix = "[Y/n]" if default else "[y/N]"
    while True:
        raw = _prompt_line(f"{question} {suffix} ", stdin, stdout).strip().lower()
        if raw == "":
            return default
        if raw in {"y", "yes"}:
            return True
        if raw in {"n", "no"}:
            return False
        stdout.write("Please answer y or n.\n")


def _collect_statuses(
    extras: Sequence[str],
    *,
    raw_requires: Sequence[str],
    provides_extras: Collection[str],
    installed_version: Callable[[str], str | None] | None,
) -> list[tuple[Choice, str]]:
    by_name = {choice.extra: choice for choice in CHOICES}
    return [
        (
            by_name[extra],
            check_extra_status(
                extra,
                raw_requires=raw_requires,
                provides_extras=provides_extras,
                installed_version=installed_version,
            ),
        )
        for extra in extras
    ]


def _torch_note() -> str:
    return (
        "note: PyTorch will be installed or upgraded. For GPU (CUDA) support, install "
        "torch and torchvision together first from "
        "https://pytorch.org/get-started/locally/ before running `odii setup` "
        "(on Windows, PyPI torch wheels are CPU-only).\n"
    )


def _runtime_hint(
    selected: Sequence[str],
    *,
    raw_requires: Sequence[str],
    provides_extras: Collection[str],
    installed_version: Callable[[str], str | None] | None,
) -> str | None:
    selected_set = set(selected)
    needs_export_check = "export" in selected_set
    needs_eval_check = "eval" in selected_set
    if not (needs_export_check or needs_eval_check):
        return None

    known_extras = {canonicalize_name(extra) for extra in provides_extras}
    status_map: dict[str, str] = {}

    def _is_available(extras: tuple[str, ...]) -> bool:
        for extra in extras:
            if extra in selected_set:
                return True
            if extra not in known_extras:
                continue
            if extra not in status_map:
                status_map[extra] = check_extra_status(
                    extra,
                    raw_requires=raw_requires,
                    provides_extras=provides_extras,
                    installed_version=installed_version,
                )
            if status_map[extra] == "installed":
                return True
        return False

    missing_export = needs_export_check and not _is_available(("torch", "detr"))
    missing_eval = needs_eval_check and not _is_available(_RUNTIME_EXTRAS)

    if missing_export and missing_eval:
        return (
            "note: export also needs a PyTorch option (--torch or --detr), and eval also "
            "needs a model runtime (--onnx, --torch, or --detr); no runtime was added "
            "automatically.\n"
        )
    if missing_export:
        return (
            "note: export also needs a PyTorch option (--torch or --detr); "
            "no runtime was added automatically.\n"
        )
    if missing_eval:
        return (
            "note: eval also needs a model runtime (--onnx, --torch, or --detr); "
            "no runtime was added automatically.\n"
        )
    return None


def run_setup(
    args: Any,
    *,
    raw_requires: Sequence[str] | None = None,
    provides_extras: Collection[str] | None = None,
    installed_version: Callable[[str], str | None] | None = None,
    installer: InstallerInfo | None = None,
    runner: Callable[..., Any] = subprocess.run,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    platform_name: str | None = None,
    prompt_select: Callable[[list[tuple[Choice, str]]], list[str]] | None = None,
    prompt_confirm: Callable[[str, bool], bool] | None = None,
    notebook: bool | None = None,
) -> int:
    """Run the `odii setup` command and return a process exit code."""
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr
    in_notebook = _in_notebook() if notebook is None else notebook

    flag_all = bool(getattr(args, "all", False))
    flag_check = bool(getattr(args, "check", False))
    flag_print = bool(getattr(args, "print", False))
    flag_yes = bool(getattr(args, "yes", False))
    use_questionary = (
        stdin is None
        and stdout is None
        and not flag_print
        and not in_notebook
        and _is_tty(out_stream)
    )
    flagged_extras = [choice.extra for choice in CHOICES if bool(getattr(args, choice.extra, False))]
    has_selection_flags = flag_all or bool(flagged_extras)

    if flag_print and flag_check:
        err_stream.write("error: --print and --check cannot be used together.\n")
        return 2
    if flag_yes and not has_selection_flags:
        err_stream.write(
            "error: --yes requires at least one selection flag (for example --onnx or --all).\n"
        )
        return 2

    try:
        if raw_requires is None or provides_extras is None:
            loaded_requires, loaded_extras = load_odii_metadata()
            if raw_requires is None:
                raw_requires = loaded_requires
            if provides_extras is None:
                provides_extras = loaded_extras

        if flag_check:
            extras_to_check = (
                [choice.extra for choice in CHOICES] if not has_selection_flags else (
                    [choice.extra for choice in CHOICES] if flag_all else flagged_extras
                )
            )
            rows = _collect_statuses(
                extras_to_check,
                raw_requires=raw_requires,
                provides_extras=provides_extras,
                installed_version=installed_version,
            )
            _render_status_table(rows, out_stream)
            if has_selection_flags and any(status != "installed" for _, status in rows):
                return 1
            return 0

        if not has_selection_flags and in_notebook:
            stream = err_stream if flag_print else out_stream
            all_rows = _collect_statuses(
                [choice.extra for choice in CHOICES],
                raw_requires=raw_requires,
                provides_extras=provides_extras,
                installed_version=installed_version,
            )
            _render_status_table(all_rows, stream)
            stream.write(_notebook_hint())
            return 2 if flag_print else 0

        if has_selection_flags:
            selected = [choice.extra for choice in CHOICES] if flag_all else flagged_extras
        else:
            if not _is_tty(in_stream):
                flags = ", ".join(f"--{choice.extra}" for choice in CHOICES)
                err_stream.write(
                    "error: interactive setup requires a terminal. "
                    f"Pass one or more flags ({flags}, --all), with --print to only show "
                    "the command, or use --check.\n"
                )
                return 2

            ui_stream = err_stream if flag_print else out_stream
            all_rows = _collect_statuses(
                [choice.extra for choice in CHOICES],
                raw_requires=raw_requires,
                provides_extras=provides_extras,
                installed_version=installed_version,
            )
            _render_interactive_header(ui_stream)
            _render_status_table(all_rows, ui_stream)

            try:
                if prompt_select is not None:
                    raw_selected = prompt_select(list(all_rows))
                elif use_questionary:
                    try:
                        raw_selected = _questionary_select(all_rows)
                    except _console_fallback_errors():
                        raw_selected = _text_select(all_rows, in_stream, ui_stream)
                else:
                    raw_selected = _text_select(all_rows, in_stream, ui_stream)
            except EOFError:
                err_stream.write("Cancelled.\n")
                return 0
            except KeyboardInterrupt:
                err_stream.write("Cancelled.\n")
                return 130

            if not raw_selected:
                ui_stream.write("No options selected; no changes made.\n")
                return 0

            catalog_order = {choice.extra: idx for idx, choice in enumerate(CHOICES)}
            selected = sorted(
                dict.fromkeys(raw_selected),
                key=lambda name: catalog_order.get(name, len(catalog_order)),
            )

        to_install, torch_will_change = build_install_requirements(
            selected,
            raw_requires=raw_requires,
            provides_extras=provides_extras,
            installed_version=installed_version,
        )

        hint = _runtime_hint(
            selected,
            raw_requires=raw_requires,
            provides_extras=provides_extras,
            installed_version=installed_version,
        )
        if hint is not None:
            err_stream.write(hint)

        if not to_install:
            if not flag_print:
                out_stream.write("Selected options are already installed.\n")
            return 0

        env_info = installer if installer is not None else detect_installer()
        if env_info.kind == "none":
            req_list = ", ".join(to_install)
            err_stream.write(
                "error: neither pip nor uv was found for this Python environment.\n"
                f"Required packages: {req_list}\n"
            )
            return 2

        cmd = [*env_info.base_cmd, *to_install]
        formatted = format_command(cmd, platform_name=platform_name)

        if flag_print:
            if env_info.in_conda:
                err_stream.write(
                    "warning: Conda environment detected. Installing with pip can conflict with "
                    "Conda-managed packages.\n"
                )
            if torch_will_change:
                err_stream.write(_torch_note())
            out_stream.write(f"{formatted}\n")
            return 0

        if env_info.externally_managed:
            err_stream.write(
                "error: this Python environment is externally managed (PEP 668).\n"
                "Create and activate a virtual environment first, for example:\n"
                "  python3 -m venv .venv\n"
                "  source .venv/bin/activate\n"
            )
            return 2

        auto_yes = flag_yes or in_notebook
        if not auto_yes and not _is_tty(in_stream):
            if torch_will_change:
                err_stream.write(_torch_note())
            err_stream.write(f"Command to run: {formatted}\n")
            err_stream.write("Non-interactive session detected; pass --yes to install.\n")
            return 2

        note_stream = err_stream if auto_yes else out_stream
        if env_info.in_conda:
            note_stream.write(
                "warning: Conda environment detected. Installing with pip can conflict with "
                "Conda-managed packages.\n"
            )
        if torch_will_change:
            note_stream.write(_torch_note())
        if in_notebook and not flag_yes:
            out_stream.write(f"{formatted}\n")

        if not auto_yes:
            default_confirm = not env_info.in_conda
            question = "Run this command now?"
            out_stream.write(f"\nWill run:\n  {formatted}\n")
            try:
                if prompt_confirm is not None:
                    confirmed = prompt_confirm(question, default_confirm)
                elif use_questionary:
                    try:
                        confirmed = _questionary_confirm(question, default_confirm)
                    except _console_fallback_errors():
                        confirmed = _text_confirm(question, default_confirm, in_stream, out_stream)
                else:
                    confirmed = _text_confirm(question, default_confirm, in_stream, out_stream)
            except EOFError:
                err_stream.write("Cancelled.\n")
                return 0
            except KeyboardInterrupt:
                err_stream.write("Cancelled.\n")
                return 130

            if not confirmed:
                out_stream.write("Cancelled; no packages installed.\n")
                return 0

        try:
            proc = runner(cmd, check=False)
        except OSError as exc:
            err_stream.write(f"error: failed to run installer: {exc}\n")
            return 2
        except KeyboardInterrupt:
            err_stream.write(
                "\nInstallation interrupted; the environment may be in an incomplete state.\n"
            )
            return 130

        if proc.returncode != 0:
            return int(proc.returncode)

        importlib.invalidate_caches()
        recheck_lookup = (
            installed_version if installed_version is not None else _default_installed_version
        )
        updated_rows = _collect_statuses(
            selected,
            raw_requires=raw_requires,
            provides_extras=provides_extras,
            installed_version=recheck_lookup,
        )
        _render_status_table(updated_rows, out_stream)
        return 0
    except SetupMetadataError as exc:
        err_stream.write(f"error: {exc}\n")
        return 2


def _parse_setup_extras(extras: Sequence[str]) -> list[str]:
    """Validate public `setup` extra names and return them in catalog order."""
    catalog = [choice.extra for choice in CHOICES]
    valid = ", ".join([*catalog, "all"])
    selected: set[str] = set()
    for raw in extras:
        name = raw.lower() if isinstance(raw, str) else None
        if name == "all":
            selected.update(catalog)
        elif name in catalog:
            selected.add(name)
        else:
            raise ValueError(f"Unknown extra {raw!r}. Valid names: {valid}.")
    return [name for name in catalog if name in selected]


def _installed_versions() -> dict[str, str]:
    """Snapshot `{canonical distribution name: version}` for installed packages."""
    versions: dict[str, str] = {}
    for dist in md.distributions():
        name = getattr(dist, "name", None)
        if not name:
            metadata = getattr(dist, "metadata", None)
            name = metadata.get("Name") if metadata is not None else None
        if name:
            versions.setdefault(canonicalize_name(name), dist.version)
    return versions


def _distribution_top_level_names(name: str) -> list[str]:
    """Infer top-level importable names from a distribution's installed files."""
    try:
        dist = md.distribution(name)
    except md.PackageNotFoundError:
        return []
    names: list[str] = []
    for file in dist.files or ():
        parts = Path(str(file)).parts
        if not parts:
            continue
        if len(parts) > 1:
            if parts[0].isidentifier():
                names.append(parts[0])
        elif parts[0].endswith((".py", ".so", ".pyd")):
            names.append(parts[0].split(".", 1)[0])
    return names


def _changed_in_use(before: Mapping[str, str], after: Mapping[str, str]) -> list[str]:
    """Return changed distribution names whose top-level modules are imported."""
    changed = [name for name, version in before.items() if after.get(name) != version]
    if not changed:
        return []
    by_dist: dict[str, list[str]] = {}
    for module, dists in md.packages_distributions().items():
        for dist in dists:
            by_dist.setdefault(canonicalize_name(dist), []).append(module)
    for name in changed:
        if name not in by_dist:
            by_dist[name] = _distribution_top_level_names(name)
    in_use = [
        name for name in changed
        if any(module in sys.modules for module in by_dist.get(name, ()))
    ]
    return sorted(in_use)


def _stream_runner(cmd: Sequence[str], **_kwargs: Any) -> subprocess.Popen[str]:
    """Run the installer, streaming output to stdout and hiding satisfied lines."""
    proc = subprocess.Popen(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.startswith("Requirement already satisfied"):
                continue
            sys.stdout.write(line)
            sys.stdout.flush()
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait()
        raise
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
    return proc


def setup(*extras: str, check: bool = False) -> None:
    """Show extra status, or install the named extras into this Python environment."""
    selected = _parse_setup_extras(extras)
    if not extras or check:
        to_check = selected if extras else [choice.extra for choice in CHOICES]
        raw_requires, provides_extras = load_odii_metadata()
        rows = _collect_statuses(
            to_check,
            raw_requires=raw_requires,
            provides_extras=provides_extras,
            installed_version=None,
        )
        _render_status_table(rows, sys.stdout)
        if not extras:
            print('To install: odii.setup("detr", "export")')
        return

    args = SimpleNamespace(
        **{choice.extra: choice.extra in selected for choice in CHOICES},
        all=any(isinstance(raw, str) and raw.lower() == "all" for raw in extras),
        check=False,
        print=False,
        yes=True,
    )
    before = _installed_versions()
    rc = run_setup(args, runner=_stream_runner)
    if rc == 130:
        raise KeyboardInterrupt
    if rc != 0:
        reason = f"odii setup failed (exit code {rc}); see the messages above."
        if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
            reason += (
                " If Internet is off for this Kaggle notebook, turn it on in the "
                "notebook settings and try again."
            )
        raise RuntimeError(reason)
    importlib.invalidate_caches()
    after = _installed_versions()
    names = _changed_in_use(before, after)
    if names:
        print(
            "Restart the session before you continue: "
            f"{', '.join(names)} changed while in use."
        )
