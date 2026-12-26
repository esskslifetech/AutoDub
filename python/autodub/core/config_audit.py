"""Static audit of configuration-key consumption (Design Law #4).

The audit parses the production package with ``ast`` and collects every literal
key passed to a config accessor::

    config.get("tts", "openvoice_clone", ...)
    self.config.get("quality_bars")
    _tts_get(config, "use_neural_tts", ...)      # implicit "tts" section

A YAML key that no production code path can read is dead weight: either wire it
up or delete it.  Tests are deliberately excluded from the scan; a key read only
by tests is still dead in production.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: Accessor helpers whose first string argument is a key of ``section``.
_SECTION_HELPERS: dict[str, str] = {
    "_tts_get": "tts",
    "_cfg_float": "tts",
    "_cfg_int": "tts",
    "_cfg_bool": "tts",
    "_pget": "prosody",
    "_pfloat": "prosody",
    "_pbool": "prosody",
    "_pint": "prosody",
}

#: Receiver expressions that denote the configuration object.
_CONFIG_RECEIVERS = {"config", "cfg", "self.config", "self._config"}


@dataclass
class ConfigUsage:
    sections: set[str] = field(default_factory=set)
    keys: set[tuple[str, str]] = field(default_factory=set)

    def merged(self) -> "ConfigUsage":
        out = ConfigUsage(sections=set(self.sections), keys=set(self.keys))
        return out

    def is_consumed(self, section: str, key: str | None) -> bool:
        if section in self.sections:
            return True
        if key is None:
            return False
        return (section, key) in self.keys


def _receiver_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _receiver_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def _const_str(node: ast.expr) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def scan_source(source: str) -> ConfigUsage:
    usage = ConfigUsage()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "get":
            recv = _receiver_name(func.value)
            if recv not in _CONFIG_RECEIVERS:
                continue
            args = node.args
            if not args:
                continue
            section = _const_str(args[0])
            if section is None:
                continue
            key = _const_str(args[1]) if len(args) > 1 else None
            if key is None:
                usage.sections.add(section)
            else:
                usage.keys.add((section, key))
        elif isinstance(func, ast.Name) and func.id == "_cfg" and len(node.args) >= 3:
            # _cfg(config, section, key, default)
            if _receiver_name(node.args[0]) in _CONFIG_RECEIVERS:
                section = _const_str(node.args[1])
                if section is not None:
                    key = _const_str(node.args[2])
                    if key is None:
                        usage.sections.add(section)
                    else:
                        usage.keys.add((section, key))
        elif isinstance(func, ast.Name) and func.id in _SECTION_HELPERS:
            section = _SECTION_HELPERS[func.id]
            args = node.args
            if len(args) >= 2:
                key = _const_str(args[1])
                if key is None:
                    usage.sections.add(section)
                else:
                    usage.keys.add((section, key))
    return usage


def scan_package(package_dir: str | Path) -> ConfigUsage:
    usage = ConfigUsage()
    for path in sorted(Path(package_dir).rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        sub = scan_source(path.read_text(encoding="utf-8"))
        usage.sections |= sub.sections
        usage.keys |= sub.keys
    return usage


def dead_config_keys(config_data: dict[str, Any], usage: ConfigUsage) -> list[str]:
    """Return dotted paths of YAML keys that no scanned accessor can consume."""
    dead: list[str] = []

    def walk(prefix: str, node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                section = prefix.split(".")[0] if prefix else str(key)
                if usage.is_consumed(prefix, str(key)) if prefix else usage.is_consumed(str(key), None):
                    continue
                if isinstance(value, dict):
                    walk(f"{prefix}.{key}" if prefix else str(key), value)
                else:
                    dead.append(f"{prefix}.{key}" if prefix else str(key))
        else:
            if not usage.is_consumed(prefix, None):
                dead.append(prefix)

    walk("", config_data)
    return sorted(dead)
