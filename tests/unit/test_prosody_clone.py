"""Unit tests for Stage 9 OpenVoice carrier cloning (no model weights needed)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

prosody = pytest.importorskip("autodub.stages.prosody")


def _carrier(sample_rate: int = 16000, seconds: float = 0.5) -> np.ndarray:
    t = np.arange(int(sample_rate * seconds), dtype=np.float32) / float(sample_rate)
    return (0.25 * np.sin(2.0 * np.pi * 180.0 * t)).astype(np.float32)


def _settings(**overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = {
        "openvoice_tau": 0.40,
        "openvoice_best_of": 2,
        "openvoice_verify": True,
        "openvoice_min_similarity": 0.40,
        "openvoice_discriminative_weight": 0.25,
        "openvoice_accent_flavour": 0.0,
        "openvoice_scene_local_weight": 0.30,
        "openvoice_tau_grid": (),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_fit_sample_count_restores_exact_carrier_length() -> None:
    audio = _carrier()

    # The vocoder is consistently ~9 ms short at 48 kHz; also cover long output.
    for target_len in (audio.size - 144, audio.size + 144, 137):
        fitted = prosody._fit_sample_count(audio, target_len)
        assert fitted.size == target_len
        assert fitted.dtype == np.float32
        assert np.isfinite(fitted).all()
        # Endpoint-anchored interpolation cannot drift the segment boundary.
        assert fitted[0] == pytest.approx(audio[0])
        assert fitted[-1] == pytest.approx(audio[-1])

    assert prosody._fit_sample_count(audio, 1).size == 1
    assert np.array_equal(prosody._fit_sample_count(audio, audio.size), audio)
    assert prosody._fit_sample_count(audio, 0).size == audio.size
    assert prosody._fit_sample_count(np.zeros(0, dtype=np.float32), 100).size == 0


def test_fit_sample_count_keeps_constant_signal_flat() -> None:
    audio = np.full(1000, 0.2, dtype=np.float32)
    fitted = prosody._fit_sample_count(audio, 987)
    assert fitted.size == 987
    assert np.allclose(fitted, 0.2, atol=1e-6)


def test_clone_is_refit_to_carrier_and_level(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[dict[str, Any]] = []
    stats = {"ok": True, "tau": 0.4, "similarity": 0.72}

    def fake_convert(clip, sr, spk_id, refs, **kwargs):
        calls.append(
            {"clip": clip, "sr": sr, "spk_id": spk_id, "refs": refs, "kwargs": kwargs}
        )
        # OpenVoice's vocoder returns a few frames fewer than the carrier.
        return np.full(clip.size - 144, 0.02, dtype=np.float32)

    monkeypatch.setattr(prosody.openvoice_clone, "convert_to_speaker", fake_convert)
    monkeypatch.setattr(prosody.openvoice_clone, "last_conversion", lambda: dict(stats))

    carrier = _carrier()
    refs = [tmp_path / "a_ref01.wav", tmp_path / "a_ref02.wav"]
    cloned, diagnostics = prosody._apply_openvoice_clone(
        carrier, refs, "spk_a", 16000, 0.0, _settings()
    )

    assert cloned is not None
    assert cloned.size == carrier.size
    assert diagnostics == stats
    assert len(calls) == 1
    assert calls[0]["refs"] == refs
    assert calls[0]["kwargs"]["min_similarity"] == 0.40
    assert calls[0]["kwargs"]["voices_dir"] == tmp_path

    # A clone at a different level is matched back to the carrier before mixing.
    target_rms = prosody._rms(carrier)
    assert prosody._rms(cloned) == pytest.approx(target_rms, rel=0.02)
    assert float(np.max(np.abs(cloned))) <= prosody.PEAK_CEILING


def test_clone_applies_utterance_gain(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    carrier = _carrier()
    monkeypatch.setattr(
        prosody.openvoice_clone,
        "convert_to_speaker",
        lambda clip, *_a, **_k: np.full(clip.size, 0.05, dtype=np.float32),
    )
    monkeypatch.setattr(prosody.openvoice_clone, "last_conversion", lambda: {"ok": True})

    neutral = prosody._apply_openvoice_clone(
        carrier, [tmp_path / "ref.wav"], "spk_a", 16000, 0.0, _settings()
    )[0]
    louder = prosody._apply_openvoice_clone(
        carrier, [tmp_path / "ref.wav"], "spk_a", 16000, 6.0, _settings()
    )[0]

    assert neutral is not None and louder is not None
    # +6 dB is clipped to the per-utterance gain limit (UTT_DYN_CLIP_DB = 4.2 dB).
    assert prosody._rms(louder) > prosody._rms(neutral) * 1.5


def test_clone_falls_back_without_reference_or_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    carrier = _carrier()

    out, stats = prosody._apply_openvoice_clone(
        carrier, [], "spk_a", 16000, 0.0, _settings()
    )
    assert out is None
    assert stats == {"ok": False, "reason": "no_reference"}

    monkeypatch.setattr(
        prosody.openvoice_clone, "convert_to_speaker", lambda *_a, **_k: None
    )
    monkeypatch.setattr(
        prosody.openvoice_clone, "last_conversion", lambda: {"ok": False, "reason": "x"}
    )
    out, stats = prosody._apply_openvoice_clone(
        carrier, [tmp_path / "ref.wav"], "spk_a", 16000, 0.0, _settings()
    )
    assert out is None
    assert stats["reason"] == "x"

    # A clone shorter than one analysis window is unusable.
    monkeypatch.setattr(
        prosody.openvoice_clone,
        "convert_to_speaker",
        lambda *_a, **_k: np.zeros(prosody.MIN_CLIP_SAMPLES - 1, dtype=np.float32),
    )
    monkeypatch.setattr(prosody.openvoice_clone, "last_conversion", lambda: {"ok": True})
    out, stats = prosody._apply_openvoice_clone(
        carrier, [tmp_path / "ref.wav"], "spk_a", 16000, 0.0, _settings()
    )
    assert out is None
    assert stats["reason"] == "empty_output"


def test_clone_exception_is_contained(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def boom(*_a, **_k):
        raise RuntimeError("converter crashed")

    monkeypatch.setattr(prosody.openvoice_clone, "convert_to_speaker", boom)
    out, stats = prosody._apply_openvoice_clone(
        _carrier(), [tmp_path / "ref.wav"], "spk_a", 16000, 0.0, _settings()
    )
    assert out is None
    assert stats == {"ok": False, "reason": "exception"}
