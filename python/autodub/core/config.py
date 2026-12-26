"""Configuration loader for Auto-Dub profiles and language metadata."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from autodub.core.errors import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIGS_DIR = REPO_ROOT / "configs"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class AutoDubConfig:
    """Hierarchical configuration manager for Auto-Dub.

    Every ``get`` is recorded so a lint test can prove that no YAML key is dead
    (Design Law #4: a config key is consumed or it is deleted).
    """

    def __init__(self, data: dict[str, Any], languages: dict[str, dict[str, Any]], profile: str = "fast") -> None:
        self.data = data
        self.languages = languages
        self.profile = profile
        self._consumed: set[tuple[str, str | None]] = set()

    def reset_consumption_log(self) -> None:
        self._consumed.clear()

    def consumed_keys(self) -> set[tuple[str, str | None]]:
        return set(self._consumed)

    def unconsumed_keys(self) -> list[str]:
        """Return dotted paths of every YAML key never read through ``get``/``language_info``."""
        dead: list[str] = []

        def walk(prefix: str, node: Any) -> None:
            if isinstance(node, dict):
                for k, v in node.items():
                    path = f"{prefix}.{k}" if prefix else str(k)
                    if (prefix, str(k)) in self._consumed or (prefix, None) in self._consumed:
                        continue
                    if isinstance(v, dict):
                        walk(path, v)
                    else:
                        dead.append(path)
            else:
                if (prefix, None) not in self._consumed:
                    dead.append(prefix)

        walk("", self.data)
        return sorted(dead)

    @classmethod
    def load(
        cls,
        profile: str = "fast",
        config_path: str | Path | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> "AutoDubConfig":
        default_file = Path(config_path) if config_path else (CONFIGS_DIR / "default.yaml")
        if not default_file.exists():
            raise ConfigError(f"Default config file not found at {default_file}")

        with open(default_file, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        profile_name = profile.lower().strip()
        profile_file = CONFIGS_DIR / "profiles" / f"{profile_name}.yaml"
        if profile_file.exists():
            with open(profile_file, "r", encoding="utf-8") as f:
                prof_data = yaml.safe_load(f) or {}
            cfg = _deep_merge(cfg, prof_data)
        elif profile_name != "default":
            raise ConfigError(
                f"Unknown quality profile '{profile}' (no configs/profiles/{profile_name}.yaml)"
            )

        if overrides:
            cfg = _deep_merge(cfg, overrides)

        lang_file = CONFIGS_DIR / "languages.yaml"
        if not lang_file.exists():
            raise ConfigError(f"Languages config file not found at {lang_file}")
        with open(lang_file, "r", encoding="utf-8") as f:
            lang_raw = yaml.safe_load(f) or {}
        languages = lang_raw.get("languages", {})

        return cls(data=cfg, languages=languages, profile=profile_name)

    def get(self, section: str, key: str | None = None, default: Any = None) -> Any:
        self._consumed.add((section, key))
        sec = self.data.get(section, {})
        if key is None:
            return sec if sec else default
        if isinstance(sec, dict):
            return sec.get(key, default)
        return default

    def language_info(self, lang_code: str) -> dict[str, Any]:
        norm = lang_code.lower().split("-")[0].strip()
        self._consumed.add((f"languages.{norm}", None))
        if norm not in self.languages:
            raise ConfigError(
                f"Unsupported language code '{lang_code}'. Supported v1 languages: { sorted(self.languages.keys()) }"
            )
        return self.languages[norm]

    @property
    def supported_languages(self) -> list[str]:
        return list(self.languages.keys())
