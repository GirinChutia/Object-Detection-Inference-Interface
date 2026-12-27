"""Executes every ```python block of docs/custom-models.md in one namespace."""
import re
from pathlib import Path

import pytest

pytest.importorskip("torch")

DOC = Path(__file__).resolve().parents[1] / "docs" / "custom-models.md"


def test_custom_models_guide_runs():
    if not DOC.is_file():
        pytest.skip("docs/ not present (e.g. installed-package test run)")
    blocks = re.findall(r"```python\n(.*?)```", DOC.read_text(), flags=re.DOTALL)
    assert len(blocks) >= 4
    from odii import registry

    ns: dict = {}
    try:
        for b in blocks:
            exec(compile(b, str(DOC), "exec"), ns)  # noqa: S102
    finally:
        registry.unregister("my-detector")
