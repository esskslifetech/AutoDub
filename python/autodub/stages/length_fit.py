"""Stage 6: Length Fit (L1 Isometric Re-decode under phoneme length constraint)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from autodub.core.config import AutoDubConfig
from autodub.core.contracts import DubProject, FitStrategy
from autodub.stages.translate import generate_translation_candidates
from autodub.utils.text import count_phonemes
from autodub.voices.duration_oracle import DurationOracle, get_oracle

MeaningGuardFn = Callable[[str, str, str], bool]


def isometric_redecode(
    src_phoneme_count: int,
    candidates: list[str],
    target_lang: str,
    min_ratio: float = 0.85,
    max_ratio: float = 1.15,
) -> tuple[str, bool, float]:
    """Select translation candidate satisfying len_tgt in [min_ratio, max_ratio] * len_src_phonemes.

    Returns (chosen_text, was_redecoded, phoneme_ratio).
    """
    src_n = max(1, src_phoneme_count)
    if not candidates:
        return "", False, 1.0

    literal = candidates[0]
    lit_n = count_phonemes(literal, target_lang)
    lit_ratio = float(lit_n) / float(src_n)

    # If candidate already fits within max_ratio (never expand a concise dub line!), keep it
    if lit_ratio <= max_ratio:
        return literal, False, lit_ratio

    best_cand = literal
    best_dist = abs(lit_ratio - 1.0)
    best_ratio = lit_ratio
    redecoded = False

    for idx, cand in enumerate(candidates[1:], start=1):
        c_n = count_phonemes(cand, target_lang)
        c_ratio = float(c_n) / float(src_n)
        dist = abs(c_ratio - 1.0)
        if dist < best_dist - 0.02:
            best_cand = cand
            best_dist = dist
            best_ratio = c_ratio
            redecoded = (cand != literal)

    return best_cand, redecoded, best_ratio


def run_length_fit(
    project: DubProject,
    config: AutoDubConfig,
    beam_cache: dict[tuple[str, str], list[str]] | None = None,
    oracle: DurationOracle | None = None,
    meaning_guard: MeaningGuardFn | None = None,
    work_dir: str | Path | None = None,
) -> tuple[DubProject, dict[tuple[str, str], bool]]:
    """L1: pick the candidate whose *predicted* duration fits the window best.

    Meaning is a hard gate (``meaning_guard``); length is the soft objective.
    ``max_redecode_attempts`` bounds how many candidates are scored per segment.
    """
    min_ratio = float(config.get("length_fit", "min_ratio", 0.85))
    max_ratio = float(config.get("length_fit", "max_ratio", 1.15))
    max_attempts = max(1, int(config.get("length_fit", "max_redecode_attempts", 4)))
    engine = str(config.get("tts", "default_engine", "carrier"))
    ora = oracle or get_oracle(work_dir)

    utt_map = {u.utt_id: u for u in project.utterances}
    l1_flags: dict[tuple[str, str], bool] = {}

    for track in project.tracks:
        lang = track.target_lang
        for seg in track.segments:
            utt = utt_map.get(seg.utt_id)
            if utt is None:
                continue
            src_ph_count = (
                len(utt.phonemes)
                if len(utt.phonemes) > 0
                else count_phonemes(utt.text_src, project.media.source_lang or "en")
            )
            cands = (beam_cache or {}).get((lang, seg.utt_id))
            if not cands:
                cands = generate_translation_candidates(utt.text_src, lang)

            window = max(0.15, float(utt.end_sec - utt.start_sec))
            literal = cands[0]
            best_text, best_cost = literal, float("inf")
            examined = 0
            for cand in cands:
                if examined >= max_attempts:
                    break
                if not cand.strip():
                    continue
                if meaning_guard is not None and not meaning_guard(utt.text_src, cand, lang):
                    continue
                examined += 1
                predicted = ora.predict(engine, lang, cand)
                ph_ratio = float(count_phonemes(cand, lang)) / float(max(1, src_ph_count))
                over = max(0.0, ph_ratio - max_ratio) + max(0.0, min_ratio - ph_ratio)
                cost = abs(predicted - window) / window + 0.5 * over
                if cost < best_cost:
                    best_text, best_cost = cand, cost

            seg.text_tgt = best_text
            was_redecoded = best_text != literal
            l1_flags[(lang, seg.utt_id)] = was_redecoded
            if was_redecoded:
                seg.fit_strategy = FitStrategy.FIT_TRANSLATE

    return project, l1_flags
