"""Unit tests for C++20 pybind11 bindings, DSP primitives, and L1-L5 TimelineFitter ladder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from autodub import cpp
from autodub.stages.length_fit import isometric_redecode

REQUIRES_NATIVE_CPP = True
_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _make_tone(duration_sec: float, f0_hz: float = 170.0, sr: int = 48000) -> np.ndarray:
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    return (0.4 * np.sin(2.0 * np.pi * f0_hz * t) + 0.15 * np.sin(4.0 * np.pi * f0_hz * t)).astype(np.float32)


def test_cpp_dsp_zero_copy_bindings() -> None:
    assert cpp.active_isa() in ("AVX2", "SSE2", "NEON", "SCALAR")
    sig = _make_tone(1.0, 180.0, 48000)

    # WSOLA, Phase Vocoder, PSOLA exact sample count
    target_n = int(0.88 * 48000)
    w_out = cpp.wsola_stretch(sig, 0.88, 48000, target_n)
    pv_out = cpp.phase_vocoder_stretch(sig, 0.88, 1024, 256, target_n)
    ps_out = cpp.psola_transform(sig, 0.88, 1.05, 48000, target_n)
    assert w_out.size == target_n
    assert pv_out.size == target_n
    assert ps_out.size == target_n

    # Polyphase resample 24k -> 48k
    sig_24k = _make_tone(1.0, 180.0, 24000)
    res_48k = cpp.polyphase_resample(sig_24k, 24000, 48000, 16)
    assert res_48k.size == 48000

    # EBU R128 loudness measurement & normalization
    norm = cpp.normalize_loudness_r128(sig, -16.0, -1.0, 48000)
    rep = cpp.measure_loudness_r128(norm, 48000)
    assert abs(rep.integrated_lufs - (-16.0)) < 1.5
    assert rep.true_peak_dbfs <= -0.5


def test_pause_squeeze_leaves_continuous_tone_untouched() -> None:
    # Regression: a steady vowel used to be classified as one long silence and
    # collapsed to a few frames. It must pass through byte-for-byte in length.
    sr = 48000
    tone = _make_tone(2.0, 180.0, sr)
    out = cpp.pause_squeeze(tone, sr, 120.0, 75.0, 0.70)
    assert out.size == tone.size
    assert np.isfinite(out).all()


def test_l1_isometric_redecode_hindi_example() -> None:
    # From Section 2 of specification:
    # EN source: "I don't think that's a good idea." -> 1.85s
    # HI literal: "मुझे नहीं लगता कि यह अच्छा विचार है।" -> +40% longer
    # Candidate banks are test fixtures now, not production hardcodes.
    beams = json.loads((_FIXTURES / "parallel_beams.json").read_text(encoding="utf-8"))
    cands = beams["i don't think that's a good idea."]["hi"]
    chosen, was_redecoded, _ = isometric_redecode(
        src_phoneme_count=22,
        candidates=cands,
        target_lang="hi",
        min_ratio=0.85,
        max_ratio=1.15,
    )
    assert was_redecoded is True
    assert chosen != cands[0]


def test_pause_squeeze_and_elastic_bindings() -> None:
    sr = 48000
    tone = _make_tone(0.5, 180.0, sr)
    silence = np.zeros(int(0.35 * sr), dtype=np.float32)
    sig = np.concatenate([tone, silence, tone])

    squeezed = cpp.pause_squeeze(sig, sr, 120.0, 75.0, 0.70)
    assert squeezed.size < sig.size
    assert squeezed.size >= sig.size - silence.size

    target = int(0.9 * sr)
    elastic = cpp.phoneme_elastic_stretch(sig, target, sr, 0.80, 1.25)
    assert elastic.size == target
    assert np.isfinite(elastic).all()

    regions = cpp.classify_elastic_regions(sig, sr)
    assert regions
    assert sum(r[1] for r in regions) == pytest.approx(sig.size, abs=sr * 0.02)

    # F0 contour + contour-level prosody transfer are part of the binding surface.
    f0 = np.asarray(cpp.extract_f0_contour_hz(tone, sr, 10.0), dtype=np.float32)
    assert f0.size > 0
    target_f0 = np.full(f0.size, 220.0, dtype=np.float32)
    out = cpp.world_prosody_transfer(tone, np.asarray(f0, dtype=np.float32), target_f0, sr, 10.0)
    assert out.size == tone.size


def test_cpp_timeline_fitter_all_ladder_levels() -> None:
    ivs = [
        cpp.SpeechInterval("utt_0", 0.50, 2.50),  # 2.0s window + 500ms trailing gap
        cpp.SpeechInterval("utt_1", 3.00, 4.00),  # 1.0s window + 40ms trailing gap (not borrowable)
        cpp.SpeechInterval("utt_2", 4.04, 5.04),
    ]
    fitter = cpp.TimelineFitter()

    # L0: FIT_NONE
    gm0 = cpp.GapMap(ivs, 6.0, 120.0, 0.40)
    r0 = fitter.fit_segment("utt_0", 0, 0.50, 2.50, _make_tone(2.01), gm0, False, False)
    assert r0.strategy == cpp.FitStrategy.FIT_NONE
    assert abs(r0.end_drift_ms) <= 1.0

    # L1: FIT_TRANSLATE
    gm1 = cpp.GapMap(ivs, 6.0, 120.0, 0.40)
    r1 = fitter.fit_segment("utt_0", 0, 0.50, 2.50, _make_tone(2.01), gm1, True, False)
    assert r1.strategy == cpp.FitStrategy.FIT_TRANSLATE

    # L2: FIT_DURATION
    gm2 = cpp.GapMap(ivs, 6.0, 120.0, 0.40)
    r2 = fitter.fit_segment("utt_0", 0, 0.50, 2.50, _make_tone(2.01), gm2, False, True)
    assert r2.strategy == cpp.FitStrategy.FIT_DURATION

    # L3: FIT_STRETCH (2.25s -> 2.00s, ratio = 0.888 >= 0.85)
    gm3 = cpp.GapMap(ivs, 6.0, 120.0, 0.40)
    r3 = fitter.fit_segment("utt_0", 0, 0.50, 2.50, _make_tone(2.25), gm3, False, False)
    assert r3.strategy == cpp.FitStrategy.FIT_STRETCH
    assert abs(r3.end_drift_ms) <= 1.0

    # L4: FIT_GAP (2.50s -> 2.00s window + borrows from 500ms trailing silence gap)
    gm4 = cpp.GapMap(ivs, 6.0, 120.0, 0.40)
    r4 = fitter.fit_segment("utt_0", 0, 0.50, 2.50, _make_tone(2.50), gm4, False, False)
    assert r4.strategy == cpp.FitStrategy.FIT_GAP
    assert r4.needs_review is False
    assert abs(r4.end_drift_ms) <= 40.0

    # L5: FIT_OVERFLOW (1.50s -> 1.00s window on utt_1 with only 40ms gap -> flags needs_review)
    gm5 = cpp.GapMap(ivs, 6.0, 120.0, 0.40)
    r5 = fitter.fit_segment("utt_1", 1, 3.00, 4.00, _make_tone(1.50), gm5, False, False)
    assert r5.strategy == cpp.FitStrategy.FIT_OVERFLOW
    assert r5.needs_review is True
