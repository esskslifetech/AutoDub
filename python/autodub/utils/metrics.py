"""Honest, shared speech metrics (word counts, WPM, cosine identity)."""

from __future__ import annotations

from typing import Any

import numpy as np


def word_count(text: str) -> int:
    return len([w for w in str(text or "").split() if w.strip()])


def words_per_minute(words: int, duration_sec: float) -> float:
    return 60.0 * float(words) / max(0.05, float(duration_sec))


def wpm_deviation(track: Any, utt_map: dict[str, Any]) -> float:
    """Target-vs-source words-per-minute deviation (%) from real counts and timestamps."""
    tgt_words = 0
    tgt_sec = 0.0
    src_words = 0
    src_sec = 0.0
    for seg in track.segments:
        tgt_words += word_count(getattr(seg, "text_tgt", ""))
        tgt_sec += max(0.0, float(seg.end_sec) - float(seg.start_sec))
        utt = utt_map.get(seg.utt_id)
        if utt is not None:
            src_words += word_count(utt.text_src)
            src_sec += max(0.0, float(utt.end_sec) - float(utt.start_sec))
    if tgt_words == 0 or tgt_sec <= 0.0 or src_words == 0 or src_sec <= 0.0:
        return 0.0
    src_wpm = words_per_minute(src_words, src_sec)
    tgt_wpm = words_per_minute(tgt_words, tgt_sec)
    return abs(tgt_wpm - src_wpm) / max(1e-6, src_wpm) * 100.0


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Honest cosine between two vectors; 0.0 when either is empty."""
    va = np.asarray(a, dtype=np.float32).flatten()
    vb = np.asarray(b, dtype=np.float32).flatten()
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.clip(np.dot(va / na, vb / nb), -1.0, 1.0))
