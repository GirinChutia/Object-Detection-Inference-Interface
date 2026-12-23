"""Parser for Darknet .cfg files.

Taken from LibreYOLO (https://github.com/LibreYOLO/libreyolo, commit 9950423b), reduced to
inference. MIT License. See LICENSE in this folder.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class CfgLayer:
    """One ``[section]`` from a cfg file: its type plus parsed options."""

    type: str
    options: dict[str, Any] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        return self.options.get(key, default)

    def get_int(self, key: str, default: int = 0) -> int:
        val = self.options.get(key)
        return int(val) if val is not None else default

    def get_float(self, key: str, default: float = 0.0) -> float:
        val = self.options.get(key)
        return float(val) if val is not None else default

    def get_int_list(self, key: str) -> list[int]:
        val = self.options.get(key)
        if val is None:
            return []
        return [int(x.strip()) for x in str(val).split(",") if x.strip() != ""]

    def get_float_list(self, key: str) -> list[float]:
        val = self.options.get(key)
        if val is None:
            return []
        return [float(x.strip()) for x in str(val).split(",") if x.strip() != ""]


def parse_cfg_text(text: str) -> tuple[dict[str, Any], list[CfgLayer]]:
    """Parse cfg text into ``(net_options, layers)``.

    ``net_options`` is the ``[net]`` block (input width/height/channels, etc.).
    ``layers`` are every subsequent section in file order. Comment lines
    (starting with ``#``) and blank lines are ignored.
    """
    net_options: dict[str, Any] = {}
    layers: list[CfgLayer] = []
    current: CfgLayer | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            if section == "net":
                current = None  # [net] options collect into net_options
            else:
                current = CfgLayer(type=section)
                layers.append(current)
            continue
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if current is None:
            # inside [net] (or before any layer — treat as net options)
            net_options[key] = value
        else:
            current.options[key] = value

    return net_options, layers


def parse_cfg_file(path: str | Path) -> tuple[dict[str, Any], list[CfgLayer]]:
    """Parse a cfg file from disk."""
    text = Path(path).read_text(encoding="utf-8")
    return parse_cfg_text(text)
