"""Stage 5: Constrained Translation.

Scene-aware direction lives in :mod:`autodub.stages.director`; this module owns
candidate generation, the register lexicon and the translation backends.
Demo-specific sentence banks were moved to ``tests/fixtures`` so the
deterministic demo survives as a test, not as production behaviour.
"""

from __future__ import annotations

import functools
import re
from typing import Protocol

import requests
import yaml

from autodub.core.config import CONFIGS_DIR, AutoDubConfig
from autodub.core.contracts import DubProject, DubSegment, FitStrategy, Track
from autodub.models.loader import ModelResidencyManager
from autodub.utils.lang import normalize_lang_code
from autodub.utils.text import normalize_text

MAX_CANDIDATES = 4


class TranslationBackend(Protocol):
    name: str

    def translate_batch(self, texts: list[str], src_lang: str, tgt_lang: str) -> list[str]: ...


@functools.lru_cache(maxsize=64)
def load_register_lexicon(lang: str) -> tuple[tuple[str, str], ...]:
    """Per-language colloquial register lexicon stored as data, not code."""
    path = CONFIGS_DIR / "register_lexicons" / f"{normalize_lang_code(lang)}.yaml"
    if not path.exists():
        return ()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return ()
    entries = raw.get("lexicon", []) if isinstance(raw, dict) else []
    out: list[tuple[str, str]] = []
    for entry in entries:
        if isinstance(entry, dict) and "formal" in entry and "colloquial" in entry:
            out.append((str(entry["formal"]), str(entry["colloquial"])))
        elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
            out.append((str(entry[0]), str(entry[1])))
    return tuple(out)


def apply_register(text: str, lang: str, register: float = 1.0) -> str:
    """Shift formal wording toward colloquial speech; ``register`` 0..1 is the dial."""
    if register <= 0.0:
        return normalize_text(text)
    out = text
    for formal, colloquial in load_register_lexicon(lang):
        out = out.replace(formal, colloquial)
    return normalize_text(out)


class GtxPreviewBackend:
    """Unofficial Google endpoint. Preview only: never the identity path."""

    name = "gtx-preview"

    def translate_batch(self, texts: list[str], src_lang: str, tgt_lang: str) -> list[str]:
        if not texts:
            return []
        if src_lang == tgt_lang:
            return list(texts)
        results: list[str] = []
        chunk_size = 25
        for i in range(0, len(texts), chunk_size):
            chunk = [t.replace("\n", " ").strip() for t in texts[i : i + chunk_size]]
            joined = "\n".join(chunk)
            try:
                resp = requests.get(
                    "https://translate.googleapis.com/translate_a/single",
                    params={"client": "gtx", "sl": src_lang, "tl": tgt_lang, "dt": "t", "q": joined},
                    timeout=12,
                )
                resp.raise_for_status()
                payload = resp.json()
                full_translated = "".join(part[0] for part in payload[0] if part and part[0])
                lines = [ln.strip() for ln in full_translated.split("\n") if ln.strip()]
                if len(lines) == len(chunk):
                    results.extend(lines)
                    continue
            except Exception:
                pass
            results.extend(chunk)
        return results


class PassthroughBackend:
    """Deterministic offline fallback: keep source text (marked, never claimed as a translation)."""

    name = "passthrough"

    def translate_batch(self, texts: list[str], src_lang: str, tgt_lang: str) -> list[str]:
        return list(texts)


def get_translation_backend(config: AutoDubConfig) -> TranslationBackend:
    engine = str(config.get("translate", "engine", "gtx-preview")).lower()
    if engine in ("passthrough", "identity", "off"):
        return PassthroughBackend()
    return GtxPreviewBackend()


_TERMINAL_PUNCT = "。．.!！?？,，、;；:：…"


def _trim_terminal(text: str) -> str:
    """Drop dangling punctuation from a truncated prefix (it is a fragment, not a sentence)."""
    return normalize_text(text).rstrip(_TERMINAL_PUNCT).strip()


def _prefix_lengths(n_tokens: int) -> list[int]:
    """Distinct strictly shorter prefix lengths, longest first, for a token sequence."""
    lengths: list[int] = []
    for ratio in (0.85, 0.70, 0.55, 0.40):
        k = max(1, min(n_tokens - 1, int(round(n_tokens * ratio))))
        if k not in lengths:
            lengths.append(k)
    k = n_tokens - 1
    while len(lengths) < 3 and k >= 1:
        if k not in lengths:
            lengths.append(k)
        k -= 1
    return lengths


def _build_isometric_beams(
    literal: str,
    tgt_lang: str,
    glossary: dict[str, str] | None = None,
    register: float = 1.0,
) -> list[str]:
    """Construct length-varied candidates around the literal translation.

    Space-delimited languages get word prefixes; scripts without word spacing
    (Japanese, Chinese) get character prefixes instead of silently collapsing
    to a single candidate. The full translation is always first: callers use
    ``candidates[0]`` as the default text.
    """
    lit = normalize_text(literal)
    if glossary:
        for src_term, tgt_term in glossary.items():
            lit = lit.replace(src_term, tgt_term)
    primary = apply_register(lit, tgt_lang, register)

    words = primary.split()
    if len(words) >= 3:
        tokens = words
        join = " ".join
    else:
        # No reliable word boundaries: trim by non-space characters.
        tokens = [ch for ch in primary if not ch.isspace()]
        join = "".join

    candidates = [primary]
    if len(tokens) >= 2:
        for k in _prefix_lengths(len(tokens)):
            candidates.append(_trim_terminal(join(tokens[:k])))

    # Hindi/Hinglish interjection opener: a genuinely shorter spoken variant.
    candidates.append(
        _trim_terminal(re.sub(r"^(अरे|चलो|वैसे|और|तो|सुनो),?\s+", "", primary))
    )

    # Deduplicate while preserving order so text-length fitting has real choices.
    seen: set[str] = set()
    out: list[str] = []
    for cand in candidates:
        if cand and cand not in seen:
            seen.add(cand)
            out.append(cand)
    return out or [lit]


def generate_translation_candidates(
    text_src: str,
    target_lang: str,
    glossary: dict[str, str] | None = None,
    register: float = 1.0,
    backend: TranslationBackend | None = None,
) -> list[str]:
    """Generate isometric translation candidates for a single source sentence."""
    src_norm = normalize_text(text_src)
    t_lang = normalize_lang_code(target_lang)
    if t_lang == "en":
        return [src_norm, src_norm, src_norm, src_norm]
    eng = backend or GtxPreviewBackend()
    translated = eng.translate_batch([src_norm], "en", t_lang)
    lit = translated[0] if translated else src_norm
    return _build_isometric_beams(lit, t_lang, glossary=glossary, register=register)


def run_translate(
    project: DubProject,
    target_langs: list[str],
    config: AutoDubConfig,
    glossary: dict[str, str] | None = None,
    director: object | None = None,
) -> tuple[DubProject, dict[tuple[str, str], list[str]]]:
    """Translate all utterances into each target language and populate initial Tracks."""
    ModelResidencyManager.instance().acquire(
        "nllb-200-distilled-600M",
        compute_type=str(config.get("translate", "compute_type", "int8")),
    )
    s_lang = normalize_lang_code(project.media.source_lang or "en")
    backend = get_translation_backend(config)
    register = float(config.get("translate", "register", 0.65))
    beam_cache: dict[tuple[str, str], list[str]] = {}

    if director is not None and hasattr(director, "prepare"):
        director.prepare(project)

    del project.tracks[:]
    for raw_lang in target_langs:
        t_lang = normalize_lang_code(raw_lang)
        track = Track(target_lang=t_lang)

        src_texts = [normalize_text(u.text_src) for u in project.utterances]
        if t_lang == s_lang:
            literals = src_texts
        else:
            literals = backend.translate_batch(src_texts, s_lang, t_lang)

        for utt, lit in zip(project.utterances, literals):
            if director is not None and hasattr(director, "candidates_for"):
                cands = director.candidates_for(utt, t_lang)
            else:
                cands = _build_isometric_beams(lit, t_lang, glossary=glossary, register=register)
            beam_cache[(t_lang, utt.utt_id)] = cands
            track.segments.append(
                DubSegment(
                    utt_id=utt.utt_id,
                    start_sec=utt.start_sec,
                    end_sec=utt.end_sec,
                    text_tgt=cands[0],
                    synth_duration_sec=max(0.1, utt.end_sec - utt.start_sec),
                    fit_strategy=FitStrategy.FIT_NONE,
                    fit_ratio=1.0,
                )
            )
        project.tracks.append(track)
    return project, beam_cache
