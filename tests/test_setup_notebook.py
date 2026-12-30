"""Tests for notebook-safe setup flows and the public `odii.setup` helper."""

from __future__ import annotations

import io
import subprocess
import sys
from types import SimpleNamespace

import pytest

_SAMPLE_EXTRAS = {"onnx", "torch", "detr", "export", "eval", "supervision", "all"}
_SAMPLE_REQUIRES = [
    'onnxruntime>=1.16; extra == "onnx"',
    'onnx>=1.15; extra == "export"',
    'onnxruntime>=1.16; extra == "export"',
    'torch>=2.1; extra == "torch"',
    'torchvision>=0.16; extra == "torch"',
    'torch>=2.6; extra == "detr"',
    'torchvision>=0.16; extra == "detr"',
    'transformers>=5.20,<6; extra == "detr"',
    'hotcoco>=1.7,<2; extra == "eval"',
    'supervision>=0.20; extra == "supervision"',
]


@pytest.fixture(autouse=True)
def _no_notebook_env(monkeypatch):
    monkeypatch.delenv("JPY_PARENT_PID", raising=False)
    monkeypatch.delenv("MPLBACKEND", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)


class _TtyStringIO(io.StringIO):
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


def _fake_installer(*, in_conda=False, externally_managed=False):
    from odii._setup import InstallerInfo

    return InstallerInfo(
        kind="pip",
        base_cmd=["/venv/bin/python", "-m", "pip", "install"],
        in_conda=in_conda,
        externally_managed=externally_managed,
    )


def _lookup(versions: dict[str, str]):
    return lambda pkg: versions.get(pkg.lower())


def _no_runner(*args, **kwargs):
    raise AssertionError("runner should not have been called")


def _never_prompt(*args, **kwargs):
    raise AssertionError("a prompt was reached in a notebook")


def _run_notebook_setup(**kwargs):
    from odii._setup import run_setup

    defaults = {
        "raw_requires": _SAMPLE_REQUIRES,
        "provides_extras": _SAMPLE_EXTRAS,
        "installed_version": _lookup({}),
        "installer": _fake_installer(),
        "runner": _no_runner,
        "stdin": io.StringIO(),
        "stdout": io.StringIO(),
        "stderr": io.StringIO(),
        "notebook": True,
        "prompt_select": _never_prompt,
        "prompt_confirm": _never_prompt,
    }
    defaults.update(kwargs)
    args = defaults.pop("args", _make_args())
    return run_setup(args, **defaults)


def test_in_notebook_detection_ignores_colab_and_kaggle_vars():
    from odii._setup import _in_notebook

    assert _in_notebook({}) is False
    assert _in_notebook({"JPY_PARENT_PID": ""}) is False
    assert _in_notebook({"JPY_PARENT_PID": "1234"}) is True
    assert _in_notebook({"MPLBACKEND": "module://matplotlib_inline.backend_inline"}) is True
    assert _in_notebook({"MPLBACKEND": "agg"}) is False
    assert _in_notebook(
        {
            "COLAB_GPU": "1",
            "COLAB_RELEASE_TAG": "release",
            "KAGGLE_KERNEL_RUN_TYPE": "Interactive",
            "KAGGLE_URL_BASE": "https://example.invalid",
        }
    ) is False


def test_run_setup_notebook_uses_env_detection(monkeypatch):
    monkeypatch.setenv("JPY_PARENT_PID", "100")
    out = io.StringIO()
    err = io.StringIO()
    rc = _run_notebook_setup(
        notebook=None,
        args=_make_args(),
        stdout=out,
        stderr=err,
    )
    assert rc == 0
    assert "notebook" in out.getvalue().lower()
    assert err.getvalue() == ""


def test_run_setup_notebook_no_flags_shows_status_and_instructions_without_prompting():
    import questionary

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(questionary, "checkbox", _never_prompt)
    monkeypatch.setattr(questionary, "confirm", _never_prompt)
    try:
        out = io.StringIO()
        err = io.StringIO()
        rc = _run_notebook_setup(
            args=_make_args(),
            stdin=_TtyStringIO("1\ny\n"),
            stdout=out,
            stderr=err,
        )
    finally:
        monkeypatch.undo()
    assert rc == 0
    text = out.getvalue()
    assert "onnx" in text and "supervision" in text
    assert "menus don't work in a notebook" in text
    assert 'odii.setup("export")' in text
    assert "!odii setup --export" in text
    assert err.getvalue() == ""


def test_run_setup_notebook_no_flags_with_print_writes_stderr_and_returns_2():
    out = io.StringIO()
    err = io.StringIO()
    rc = _run_notebook_setup(args=_make_args(print=True), stdout=out, stderr=err)
    assert rc == 2
    assert out.getvalue() == ""
    text = err.getvalue()
    assert "menus don't work in a notebook" in text
    assert 'odii.setup("export")' in text
    assert "!odii setup --export" in text


def test_run_setup_notebook_tty_selection_flags_confirm_by_naming_without_prompting():
    calls = []

    def _runner(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return SimpleNamespace(returncode=0)

    out = _TtyStringIO()
    err = io.StringIO()
    rc = _run_notebook_setup(
        args=_make_args(onnx=True),
        stdin=_TtyStringIO("n\n"),
        stdout=out,
        stderr=err,
        runner=_runner,
    )
    assert rc == 0
    assert len(calls) == 1
    assert calls[0][0] == ["/venv/bin/python", "-m", "pip", "install", "onnxruntime>=1.16"]
    assert "/venv/bin/python -m pip install 'onnxruntime>=1.16'" in out.getvalue()
    assert "pass --yes" not in err.getvalue()


def test_run_setup_notebook_keeps_conda_warning_pep668_refusal_print_and_check():
    # Conda warning is still emitted.
    calls = []
    out_conda = io.StringIO()
    err_conda = io.StringIO()
    rc = _run_notebook_setup(
        args=_make_args(onnx=True),
        installer=_fake_installer(in_conda=True),
        runner=lambda cmd, **kw: (calls.append(cmd), SimpleNamespace(returncode=0))[1],
        stdout=out_conda,
        stderr=err_conda,
    )
    assert rc == 0
    assert len(calls) == 1
    assert "conda" in (out_conda.getvalue() + err_conda.getvalue()).lower()

    # PEP 668 refusal is unchanged.
    out_pep = io.StringIO()
    err_pep = io.StringIO()
    rc_pep = _run_notebook_setup(
        args=_make_args(onnx=True),
        installer=_fake_installer(externally_managed=True),
        stdout=out_pep,
        stderr=err_pep,
    )
    assert rc_pep == 2
    assert "python3 -m venv .venv" in err_pep.getvalue()

    # --print still prints the raw command and does not install.
    out_print = io.StringIO()
    err_print = io.StringIO()
    rc_print = _run_notebook_setup(
        args=_make_args(onnx=True, print=True),
        stdout=out_print,
        stderr=err_print,
        platform_name="linux",
    )
    assert rc_print == 0
    assert out_print.getvalue() == (
        "/venv/bin/python -m pip install 'onnxruntime>=1.16'\n"
    )

    # --check still reports status and returns 1 for missing requested extras.
    out_check = io.StringIO()
    err_check = io.StringIO()
    rc_check = _run_notebook_setup(
        args=_make_args(onnx=True, check=True),
        stdout=out_check,
        stderr=err_check,
    )
    assert rc_check == 1
    assert "not installed" in out_check.getvalue()
    assert 'odii.setup("export")' not in out_check.getvalue()


def test_run_setup_outside_notebook_still_requires_terminal_or_flags():
    out = io.StringIO()
    err = io.StringIO()
    rc = _run_notebook_setup(notebook=False, args=_make_args(), stdout=out, stderr=err)
    assert rc == 2
    assert "--onnx" in err.getvalue()


def test_public_setup_status_table_and_install_hint(capsys, monkeypatch):
    import odii
    from odii import _setup

    monkeypatch.setattr(_setup, "load_odii_metadata", lambda: (_SAMPLE_REQUIRES, _SAMPLE_EXTRAS))
    monkeypatch.setattr(_setup, "_default_installed_version", lambda pkg: None)
    monkeypatch.setattr(_setup, "run_setup", lambda *a, **kw: pytest.fail("must not install"))

    assert odii.setup() is None
    text = capsys.readouterr().out
    for choice in _setup.CHOICES:
        assert choice.extra in text
    assert 'odii.setup("detr", "export")' in text

    assert odii.setup(check=True) is None
    text = capsys.readouterr().out
    for choice in _setup.CHOICES:
        assert choice.extra in text
    assert 'odii.setup("detr", "export")' in text

    assert odii.setup("DETR", "export", check=True) is None
    text = capsys.readouterr().out
    assert "detr" in text and "export" in text
    assert "onnx" not in text
    assert 'odii.setup("detr", "export")' not in text


def test_public_setup_rejects_unknown_names_before_anything_runs(monkeypatch):
    import odii
    from odii import _setup

    monkeypatch.setattr(_setup, "load_odii_metadata", lambda: pytest.fail("must not load"))
    monkeypatch.setattr(_setup, "_installed_versions", lambda: pytest.fail("must not snapshot"))
    monkeypatch.setattr(_setup, "run_setup", lambda *a, **kw: pytest.fail("must not install"))

    for bad in ("bogus", "1", "0", "detr,export", "detr "):
        with pytest.raises(ValueError) as exc:
            odii.setup(bad)
        message = str(exc.value)
        assert "onnx" in message and "supervision" in message and "all" in message

    with pytest.raises(ValueError):
        odii.setup("onnx", "nope")


def test_public_setup_installs_named_extras_and_all_with_yes(monkeypatch):
    import odii
    from odii import _setup

    calls = []

    def _fake_run_setup(args, **kwargs):
        calls.append((args, kwargs))
        return 0

    monkeypatch.setattr(_setup, "run_setup", _fake_run_setup)
    monkeypatch.setattr(_setup, "_installed_versions", dict)

    assert odii.setup("detr", "EXPORT") is None
    args, kwargs = calls[-1]
    assert args.yes is True
    assert args.detr is True and args.export is True
    assert args.onnx is False and args.torch is False and args.eval is False
    assert args.supervision is False and args.all is False
    assert kwargs["runner"] is _setup._stream_runner

    assert odii.setup("all", "detr") is None
    args, _ = calls[-1]
    assert args.yes is True
    assert args.all is True
    for choice in _setup.CHOICES:
        assert getattr(args, choice.extra) is True


def test_public_setup_nonzero_raises_runtime_error_with_kaggle_hint(monkeypatch):
    import odii
    from odii import _setup

    monkeypatch.setattr(_setup, "_installed_versions", dict)
    monkeypatch.setattr(_setup, "run_setup", lambda *a, **kw: 5)

    with pytest.raises(RuntimeError) as exc:
        odii.setup("onnx")
    message = str(exc.value)
    assert "\n" not in message
    assert message == "odii setup failed (exit code 5); see the messages above."
    assert "Kaggle" not in message

    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    with pytest.raises(RuntimeError) as exc:
        odii.setup("onnx")
    message = str(exc.value)
    assert "\n" not in message
    assert "5" in message
    assert (
        "If Internet is off for this Kaggle notebook, turn it on in the notebook "
        "settings and try again."
    ) in message


def test_public_setup_interrupt_130_raises_keyboard_interrupt(monkeypatch):
    import odii
    from odii import _setup

    monkeypatch.setattr(_setup, "_installed_versions", dict)
    monkeypatch.setattr(_setup, "run_setup", lambda *a, **kw: 130)
    with pytest.raises(KeyboardInterrupt):
        odii.setup("onnx")


def test_stream_runner_real_subprocess_streams_and_hides_satisfied(capsys):
    from odii._setup import _stream_runner

    script = (
        "import sys\n"
        "print('Requirement already satisfied: foo', flush=True)\n"
        "print('Collecting bar', flush=True)\n"
        "print('Installing bar', flush=True)\n"
    )
    proc = _stream_runner([sys.executable, "-c", script])
    assert proc.returncode == 0
    out = capsys.readouterr().out
    assert "Requirement already satisfied" not in out
    assert "Collecting bar" in out
    assert "Installing bar" in out
    assert out.index("Collecting bar") < out.index("Installing bar")


def test_stream_runner_delivers_lines_live(monkeypatch, tmp_path):
    from odii._setup import _stream_runner

    marker = tmp_path / "line_seen"
    script = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "print('Collecting live-line', flush=True)\n"
        f"marker = Path({str(marker)!r})\n"
        "deadline = time.monotonic() + 10\n"
        "while time.monotonic() < deadline:\n"
        "    if marker.exists():\n"
        "        sys.exit(0)\n"
        "    time.sleep(0.02)\n"
        "sys.exit(1)\n"
    )
    seen = {"text": ""}

    class _MarkerStdout:
        def write(self, text):
            seen["text"] += text
            if "Collecting live-line" in text:
                marker.write_text("seen", encoding="utf-8")
            return len(text)

        def flush(self):
            pass

    monkeypatch.setattr(sys, "stdout", _MarkerStdout())
    proc = _stream_runner([sys.executable, "-c", script])
    assert proc.returncode == 0
    assert "Collecting live-line" in seen["text"]


def test_stream_runner_keyboard_interrupt_terminates_and_waits(monkeypatch):
    from odii import _setup

    events = []

    class _FakeProc:
        stdout = None

        def terminate(self):
            events.append("terminate")

        def wait(self):
            events.append("wait")
            return 0

    class _FakeStdout:
        def __iter__(self):
            return self

        def __next__(self):
            raise KeyboardInterrupt

        def close(self):
            events.append("close")

    fake_proc = _FakeProc()
    fake_proc.stdout = _FakeStdout()

    captured = {}

    def _fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return fake_proc

    monkeypatch.setattr(_setup.subprocess, "Popen", _fake_popen)
    with pytest.raises(KeyboardInterrupt):
        _setup._stream_runner(["installer", "pkg"])
    assert captured["cmd"] == ["installer", "pkg"]
    assert captured["kwargs"] == {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "errors": "replace",
    }
    assert events[:2] == ["terminate", "wait"]


class _FakeDist:
    def __init__(self, name: str, version: str):
        self.metadata = {"Name": name}
        self.version = version


def test_public_setup_restart_notice_uses_packages_distributions(monkeypatch, capsys):
    import odii
    from odii import _setup

    state = {"Fake-InUse": "1.0", "Other": "1.0"}
    monkeypatch.setattr(
        _setup.md,
        "distributions",
        lambda: [_FakeDist(name, version) for name, version in state.items()],
    )
    monkeypatch.setattr(
        _setup.md,
        "packages_distributions",
        lambda: {
            "odii_fake_mod_inuse": ["Fake-InUse"],
            "odii_fake_mod_new": ["Fake-New"],
            "odii_fake_mod_other": ["Other"],
        },
    )
    monkeypatch.setitem(sys.modules, "odii_fake_mod_inuse", object())
    monkeypatch.setitem(sys.modules, "odii_fake_mod_new", object())

    def _fake_run_setup(args, **kwargs):
        state["Fake-InUse"] = "2.0"
        state["Other"] = "2.0"
        state["Fake-New"] = "1.0"
        return 0

    monkeypatch.setattr(_setup, "run_setup", _fake_run_setup)

    invalidated = []
    monkeypatch.setattr(_setup.importlib, "invalidate_caches", lambda: invalidated.append(True))

    assert odii.setup("onnx") is None
    out = capsys.readouterr().out
    assert invalidated == [True]
    assert (
        "Restart the session before you continue: fake-inuse changed while in use."
        in out
    )
    assert "Fake-New" not in out and "fake-new" not in out
    assert "other" not in out


def test_changed_in_use_detects_imported_numpy(monkeypatch):
    import numpy  # noqa: F401

    from odii import _setup

    assert _setup._changed_in_use({"numpy": "0"}, {"numpy": "1"}) == ["numpy"]

    monkeypatch.setattr(_setup.md, "packages_distributions", dict)
    assert _setup._changed_in_use({"numpy": "0"}, {"numpy": "1"}) == ["numpy"]


def test_installed_versions_prefers_first_distribution_on_sys_path(monkeypatch, tmp_path):
    from odii import _setup

    first = tmp_path / "first"
    second = tmp_path / "second"
    for site, version in ((first, "2.0"), (second, "1.0")):
        dist_info = site / f"Demo_Pkg-{version}.dist-info"
        dist_info.mkdir(parents=True)
        (dist_info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: Demo-Pkg\nVersion: {version}\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(sys, "path", [str(first), str(second), *sys.path])
    assert _setup._installed_versions()["demo-pkg"] == "2.0"


def test_import_odii_public_setup_is_lazy_and_never_imports_torch_or_cv2():
    code = (
        "import sys\n"
        "import odii\n"
        "assert callable(odii.setup)\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
        "assert 'cv2' not in sys.modules, 'cv2 was imported'\n"
        "assert 'odii.models' not in sys.modules, 'model code was imported'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
