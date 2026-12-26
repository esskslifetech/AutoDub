"""Language code normalization and metadata helpers."""

from __future__ import annotations

from typing import Any

from autodub.core.config import AutoDubConfig

SUPPORTED_V1_LANGS = (
    "en", "hi", "es", "fr", "de", "ja", "zh",
    "ar", "pt", "ko", "id", "ta", "te", "bn",
)


def normalize_lang_code(lang: str) -> str:
    """Normalize BCP-47 or ISO-639 code (e.g., 'hi-IN' -> 'hi')."""
    code = lang.strip().lower().replace("_", "-").split("-")[0]
    aliases = {
        "eng": "en",
        "hin": "hi",
        "spa": "es",
        "fra": "fr",
        "deu": "de",
        "jpn": "ja",
        "zho": "zh",
        "cmn": "zh",
        "arb": "ar",
        "ara": "ar",
        "por": "pt",
        "kor": "ko",
        "ind": "id",
        "tam": "ta",
        "tel": "te",
        "ben": "bn",
    }
    return aliases.get(code, code)


def get_lang_metadata(lang: str, config: AutoDubConfig | None = None) -> dict[str, Any]:
    """Return full language configuration dictionary."""
    cfg = config or AutoDubConfig.load()
    code = normalize_lang_code(lang)
    return cfg.language_info(code)


def is_rtl_language(lang: str, config: AutoDubConfig | None = None) -> bool:
    """Return True if the language uses a right-to-left script (e.g., Arabic)."""
    meta = get_lang_metadata(lang, config)
    return bool(meta.get("rtl", False))
