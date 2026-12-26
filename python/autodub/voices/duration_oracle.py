"""DurationOracle: a tiny online ridge model of a carrier's real speaking duration.

v1 counted phonemes and guessed. The oracle learns from every synthesis actually
run (persisted in the work cache): features are IPA-class counts, punctuation
pauses, word/syllable counts and the requested rate; the target is the measured
output duration. After a handful of observations predictions beat the heuristic,
and L1/L2 can choose text and rate *before* destructive time-stretching.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from autodub.utils.lang import get_lang_metadata
from autodub.utils.text import count_syllables, phonemize_ipa

VOWELS = set("aeiouɑɛɪɔʊəɜɐæøœyɯɤʌɒ")
NASALS = set("mnŋɲɳɴ")
FRICATIVES = set("sfvθðʃʒxzçɣχħh")
STOPS = set("pbtdkgqʔ")
FEATURE_DIM = 10
RIDGE_LAMBDA = 1.5
MIN_OBSERVATIONS = 8


def _ipa_classes(text: str, lang: str) -> tuple[int, int, int, int, int, int]:
    phones = phonemize_ipa(text, lang)
    n_v = sum(1 for p in phones if any(c in VOWELS for c in p))
    n_n = sum(1 for p in phones if any(c in NASALS for c in p))
    n_f = sum(1 for p in phones if any(c in FRICATIVES for c in p))
    n_s = sum(1 for p in phones if any(c in STOPS for c in p))
    n_other = max(0, len(phones) - (n_v + n_n + n_f + n_s))
    pauses = sum(1 for ch in text if ch in ",.;:!?")
    return n_v, n_n, n_f, n_s, n_other, pauses


def extract_features(
    text: str,
    lang: str,
    rate: float = 1.0,
    register: float = 1.0,
) -> np.ndarray:
    """Fixed-order duration features for one line."""
    n_v, n_n, n_f, n_s, n_other, pauses = _ipa_classes(text, lang)
    words = max(1, len(text.split()))
    syll = max(1, count_syllables(text, lang))
    rate = float(np.clip(rate, 0.5, 2.0))
    return np.asarray(
        [1.0, float(syll), float(n_v), float(n_f), float(n_s), float(n_n), float(n_other), float(pauses), float(words), 1.0 / rate],
        dtype=np.float64,
    )


@dataclass
class _RidgeState:
    gram: np.ndarray = field(default_factory=lambda: np.zeros((FEATURE_DIM, FEATURE_DIM), dtype=np.float64))
    rhs: np.ndarray = field(default_factory=lambda: np.zeros(FEATURE_DIM, dtype=np.float64))
    count: int = 0


class DurationOracle:
    """Per-(engine, language) online ridge regressor with disk persistence."""

    def __init__(self, path: str | Path | None = None) -> None:
        self._path = Path(path) if path else None
        self._states: dict[str, _RidgeState] = {}
        self._lock = threading.RLock()
        if self._path and self._path.exists():
            self._load()

    @staticmethod
    def _key(engine: str, lang: str) -> str:
        return f"{engine}::{lang}"

    def _load(self) -> None:
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))  # type: ignore[union-attr]
        except Exception:
            return
        for key, item in (raw or {}).items():
            st = _RidgeState(
                gram=np.asarray(item.get("gram", np.zeros((FEATURE_DIM, FEATURE_DIM))), dtype=np.float64),
                rhs=np.asarray(item.get("rhs", np.zeros(FEATURE_DIM)), dtype=np.float64),
                count=int(item.get("count", 0)),
            )
            if st.gram.shape == (FEATURE_DIM, FEATURE_DIM) and st.rhs.shape == (FEATURE_DIM,):
                self._states[key] = st

    def save(self) -> None:
        if self._path is None:
            return
        with self._lock:
            payload = {
                key: {"gram": st.gram.tolist(), "rhs": st.rhs.tolist(), "count": st.count}
                for key, st in self._states.items()
            }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(payload), encoding="utf-8")

    def observation_count(self, engine: str, lang: str) -> int:
        with self._lock:
            st = self._states.get(self._key(engine, lang))
            return int(st.count) if st else 0

    def _weights(self, engine: str, lang: str) -> np.ndarray | None:
        with self._lock:
            st = self._states.get(self._key(engine, lang))
            if st is None or st.count < MIN_OBSERVATIONS:
                return None
            a = st.gram + RIDGE_LAMBDA * np.eye(FEATURE_DIM)
            b = st.rhs
        try:
            return np.linalg.solve(a, b)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(a, b, rcond=None)[0]

    def predict(
        self,
        engine: str,
        lang: str,
        text: str,
        rate: float = 1.0,
        register: float = 1.0,
        learned_weight: float = 1.0,
    ) -> float:
        """Predicted synth duration in seconds (learned, blended with the cold-start prior)."""
        x = extract_features(text, lang, rate=rate, register=register)
        prior_syll = max(1, count_syllables(text, lang))
        try:
            syll_per_sec = float(get_lang_metadata(lang).get("avg_syll_per_sec", 4.8))
        except Exception:
            syll_per_sec = 4.8
        prior = prior_syll / max(0.5, syll_per_sec) / max(0.5, float(rate))
        w = self._weights(engine, lang)
        if w is None:
            return float(max(0.05, prior))
        learned = float(max(0.05, x @ w))
        blend = float(np.clip(learned_weight, 0.0, 1.0))
        return float(max(0.05, blend * learned + (1.0 - blend) * prior))

    def observe(
        self,
        engine: str,
        lang: str,
        text: str,
        measured_sec: float,
        rate: float = 1.0,
        register: float = 1.0,
    ) -> None:
        """Online ridge update from one real synthesis measurement."""
        if measured_sec <= 0.0:
            return
        x = extract_features(text, lang, rate=rate, register=register)
        key = self._key(engine, lang)
        with self._lock:
            st = self._states.setdefault(key, _RidgeState())
            st.gram += np.outer(x, x)
            st.rhs += x * float(measured_sec)
            st.count += 1
        self.save()


_ORACLES: dict[str, DurationOracle] = {}
_ORACLES_LOCK = threading.Lock()


def get_oracle(cache_dir: str | Path | None = None) -> DurationOracle:
    """Process-wide oracle for a given cache directory."""
    key = str(Path(cache_dir).resolve()) if cache_dir else "<memory>"
    with _ORACLES_LOCK:
        if key not in _ORACLES:
            path = Path(cache_dir) / "duration_oracle.json" if cache_dir else None
            _ORACLES[key] = DurationOracle(path)
        return _ORACLES[key]


def oracle_summary(oracle: DurationOracle, engine: str, lang: str) -> dict[str, Any]:
    n = oracle.observation_count(engine, lang)
    return {"engine": engine, "lang": lang, "observations": n, "learned": n >= MIN_OBSERVATIONS}
