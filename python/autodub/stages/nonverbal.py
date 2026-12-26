"""NonVerbalKeep (M7): laughs, breaths, sighs and cries are performance, not noise.

Detects voiced-but-wordless regions (speech activity with no transcript, plus
periodicity for laughter) and preserves the *original* source audio there while
ducking the dub around them. This is the cheapest "sounds like the scene" win.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class NonVerbalRegion:
    start_sec: float
    end_sec: float
    kind: str  # "breath" | "laugh" | "cry" | "unknown"
    confidence: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "start_sec": round(self.start_sec, 3),
            "end_sec": round(self.end_sec, 3),
            "kind": self.kind,
            "confidence": round(self.confidence, 3),
        }


def _periodicity(samples: np.ndarray, sample_rate: int) -> float:
    """Normalized autocorrelation peak in the 3-8 Hz envelope-modulation band."""
    hop = max(1, int(0.01 * sample_rate))
    n = samples.size // hop
    if n < 16:
        return 0.0
    frames = samples[: n * hop].reshape(n, hop)
    env = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    env = env - float(np.mean(env))
    if float(np.std(env)) < 1e-6:
        return 0.0
    ac = np.correlate(env, env, mode="full")[env.size - 1 :]
    ac /= max(1e-9, ac[0])
    lo = max(1, int(0.01 * sample_rate / (8.0 * hop)) if hop else 3)
    hi = min(ac.size - 1, int(1.0 / (3.0 * 0.01)))
    if hi <= lo:
        return 0.0
    return float(np.clip(np.max(ac[lo:hi]), 0.0, 1.0))


def detect_nonverbal_regions(
    samples: np.ndarray,
    sample_rate: int,
    utterances: list[Any],
) -> list[NonVerbalRegion]:
    """Regions with speech energy but no words; classify by periodicity."""
    regions: list[NonVerbalRegion] = []
    audio = np.asarray(samples, dtype=np.float32)
    for utt in utterances:
        text = getattr(utt, "text_src", "") or ""
        if text.strip():
            continue
        s0 = max(0, int(round(float(utt.start_sec) * sample_rate)))
        s1 = min(audio.size, int(round(float(utt.end_sec) * sample_rate)))
        if s1 - s0 < int(0.12 * sample_rate):
            continue
        clip = audio[s0:s1]
        rms = float(np.sqrt(np.mean(clip * clip) + 1e-12))
        if rms < 1e-4:
            continue
        per = _periodicity(clip, sample_rate)
        if per > 0.45:
            kind, conf = "laugh", per
        elif per > 0.25:
            kind, conf = "cry", per
        else:
            kind, conf = "breath", 1.0 - per
        regions.append(NonVerbalRegion(float(utt.start_sec), float(utt.end_sec), kind, conf))
    return regions


def merge_regions(regions: list[NonVerbalRegion], max_gap_sec: float = 0.05) -> list[NonVerbalRegion]:
    if not regions:
        return []
    ordered = sorted(regions, key=lambda r: r.start_sec)
    out = [ordered[0]]
    for r in ordered[1:]:
        prev = out[-1]
        if r.start_sec <= prev.end_sec + max_gap_sec:
            out[-1] = NonVerbalRegion(prev.start_sec, max(prev.end_sec, r.end_sec), prev.kind, max(prev.confidence, r.confidence))
        else:
            out.append(r)
    return out


def region_mask(
    regions: list[NonVerbalRegion],
    num_samples: int,
    sample_rate: int,
    pad_ms: float = 30.0,
) -> np.ndarray:
    """Boolean sample mask of preserved original audio."""
    mask = np.zeros(num_samples, dtype=bool)
    pad = int(pad_ms * sample_rate / 1000.0)
    for r in regions:
        s0 = max(0, int(round(r.start_sec * sample_rate)) - pad)
        s1 = min(num_samples, int(round(r.end_sec * sample_rate)) + pad)
        if s1 > s0:
            mask[s0:s1] = True
    return mask


def duck_dub_in_regions(
    dub: np.ndarray,
    regions: list[NonVerbalRegion],
    sample_rate: int,
    duck_db: float = -9.0,
    fade_ms: float = 12.0,
) -> np.ndarray:
    """Attenuate the dubbed voice under preserved non-verbal performance."""
    out = np.asarray(dub, dtype=np.float32).copy()
    if out.size == 0 or not regions:
        return out
    gain = np.ones(out.size, dtype=np.float32)
    duck = float(10.0 ** (duck_db / 20.0))
    fade = max(1, int(fade_ms * sample_rate / 1000.0))
    for r in regions:
        s0 = max(0, int(round(r.start_sec * sample_rate)))
        s1 = min(out.size, int(round(r.end_sec * sample_rate)))
        if s1 <= s0:
            continue
        gain[s0:s1] = np.minimum(gain[s0:s1], duck)
        f = min(fade, (s1 - s0) // 2)
        if f > 1:
            ramp = np.linspace(1.0, duck, f, dtype=np.float32)
            gain[s0 : s0 + f] = np.minimum(gain[s0 : s0 + f], ramp)
            gain[s1 - f : s1] = np.minimum(gain[s1 - f : s1], ramp[::-1])
    return np.ascontiguousarray(out * gain, dtype=np.float32)
