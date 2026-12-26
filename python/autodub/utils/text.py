"""Text normalization, G2P (espeak-ng IPA), and phoneme/syllable utilities."""

from __future__ import annotations

import re
import subprocess
from functools import lru_cache

from autodub.utils.lang import get_lang_metadata, normalize_lang_code

_MULTISPACE_RE = re.compile(r"\s+")
_STRESS_MARKS_RE = re.compile(r"[ˈˌːˑ|‖\u200d]")
_LANG_TAG_RE = re.compile(r"\([a-z\-]+\)")


def normalize_text(text: str) -> str:
    """Clean whitespace and standardize punctuation for ASR/MT/TTS."""
    cleaned = text.strip()
    cleaned = _MULTISPACE_RE.sub(" ", cleaned)
    return cleaned


@lru_cache(maxsize=4096)
def phonemize_ipa(text: str, lang: str = "en") -> list[str]:
    """Convert text into a list of IPA phoneme symbols using espeak-ng --sep=_ --ipa."""
    cleaned = normalize_text(text)
    if not cleaned:
        return []
    code = normalize_lang_code(lang)
    try:
        meta = get_lang_metadata(code)
        voice = meta.get("espeak_voice", code)
    except Exception:
        voice = code

    try:
        proc = subprocess.run(
            ["espeak-ng", "--sep=_", "-q", "-v", voice, "--ipa", cleaned],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        raw_ipa = proc.stdout.strip()
        if raw_ipa:
            raw_ipa = _LANG_TAG_RE.sub("", raw_ipa)
            raw_ipa = _STRESS_MARKS_RE.sub("", raw_ipa)
            tokens: list[str] = []
            for word_chunk in raw_ipa.split():
                for ph in word_chunk.split("_"):
                    ph_clean = ph.strip()
                    if ph_clean:
                        tokens.append(ph_clean)
            if tokens:
                return tokens
    except Exception:
        pass

    # Deterministic fallback character-level grapheme-to-phoneme approximation
    chars = [c for c in cleaned.lower() if c.isalnum()]
    return chars if chars else ["ə"]


def count_phonemes(text: str, lang: str = "en") -> int:
    """Return total IPA phoneme count for text in given language."""
    return max(1, len(phonemize_ipa(text, lang)))


def count_syllables(text: str, lang: str = "en") -> int:
    """Estimate syllable count across Latin, Indic, CJK, and Arabic scripts."""
    cleaned = normalize_text(text)
    if not cleaned:
        return 1
    code = normalize_lang_code(lang)

    # For CJK / Japanese, each kana/hanzi approximates a mora/syllable
    if code in ("ja", "zh", "ko"):
        cjk_chars = [c for c in cleaned if ord(c) > 0x2E80]
        if cjk_chars:
            return max(1, len(cjk_chars))

    # Use phoneme stream vowel-nucleus count as language-agnostic syllable estimator
    phones = phonemize_ipa(cleaned, code)
    vowel_Like = set("aeiouɑɛɪɔʊəɜɐæøœyɯɤʌɒaːiːuːeːoː")
    syll = sum(1 for p in phones if any(ch in vowel_Like for ch in p))
    if syll > 0:
        return syll
    return max(1, len(phones) // 2)
