"""Unit tests for the clean reference bank and OpenVoice clone selection."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from autodub.voices import openvoice_clone
from autodub.voices.reference import (
    build_reference_bank,
    extract_reference_clips,
    find_reference_clips,
    load_reference_manifest,
    save_reference_bank,
)


@dataclass
class _Utt:
    speaker_id: str
    start_sec: float
    end_sec: float


def _voiced_tone(freq: float, duration_sec: float, sample_rate: int) -> np.ndarray:
    t = np.arange(int(duration_sec * sample_rate), dtype=np.float32) / float(sample_rate)
    wave = sum(
        np.sin(2.0 * np.pi * freq * harmonic * t) / float(harmonic)
        for harmonic in (1, 2, 3)
    )
    edge = max(1, int(0.020 * sample_rate))
    env = np.ones_like(t)
    ramp = np.linspace(0.0, 1.0, edge, dtype=np.float32)
    env[:edge] *= ramp
    env[-edge:] *= ramp[::-1]
    return (0.075 * wave * env).astype(np.float32)


def _two_speaker_scene(sample_rate: int = 16000) -> tuple[np.ndarray, list[_Utt]]:
    duration = 6.0
    rng = np.random.default_rng(7)
    source = (rng.standard_normal(int(duration * sample_rate)) * 0.0015).astype(np.float32)
    utterances: list[_Utt] = []

    def place(speaker: str, start: float, end: float, freq: float) -> None:
        s0 = int(start * sample_rate)
        tone = _voiced_tone(freq, end - start, sample_rate)
        source[s0 : s0 + tone.size] += tone
        utterances.append(_Utt(speaker, start, end))

    place("spk_a", 0.35, 1.35, 210.0)
    place("spk_b", 1.55, 2.55, 135.0)
    place("spk_a", 2.75, 3.95, 210.0)
    place("spk_b", 4.15, 5.15, 135.0)
    place("spk_a", 5.30, 5.90, 210.0)
    return source, utterances


def test_extract_reference_clips_returns_continuous_clean_speech() -> None:
    sr = 16000
    source, utterances = _two_speaker_scene(sr)

    clips = extract_reference_clips(
        source,
        utterances,
        "spk_a",
        sr,
        max_total_sec=4.0,
        max_clip_sec=1.5,
        min_clip_sec=0.4,
        denoise=True,
        isolation_thr_db=-40.0,
    )

    assert clips, "speaker A should produce usable reference clips"
    assert len(clips) <= 3
    assert sum(c.duration_sec for c in clips) <= 4.1
    assert len({round(c.start_sec, 3) for c in clips}) == len(clips)
    for clip in clips:
        assert 0.4 <= clip.duration_sec <= 1.6
        assert clip.sample_rate == sr
        assert np.isfinite(clip.samples).all()
        assert abs(float(np.mean(clip.samples))) < 0.05
        # Frame-spliced references produce impulse clicks at every 25 ms join.
        assert float(np.max(np.abs(np.diff(clip.samples)))) < 0.5
        assert clip.score > 0.0
        assert clip.snr_db >= 0.0

    pooled, pooled_clips = build_reference_bank(
        source,
        utterances,
        "spk_a",
        sr,
        max_total_sec=2.5,
        max_clip_sec=1.5,
        min_clip_sec=0.4,
    )
    assert pooled_clips
    assert pooled.size > 0
    assert pooled.size <= int(2.5 * sr) + 1
    assert np.isfinite(pooled).all()
    assert float(np.max(np.abs(pooled))) <= 0.96


def test_reference_bank_manifest_roundtrip_and_fallbacks(tmp_path: Path) -> None:
    sr = 16000
    source, utterances = _two_speaker_scene(sr)
    clips = extract_reference_clips(
        source, utterances, "spk_a", sr, max_total_sec=4.0, max_clip_sec=1.5
    )
    pooled, _ = build_reference_bank(source, utterances, "spk_a", sr, max_total_sec=2.5)

    manifest = save_reference_bank(
        tmp_path, "slug", "spk_a", clips, pooled, sr, extra={"project_id": "p1"}
    )
    assert manifest["clip_meta"]
    assert manifest["total_duration_sec"] > 0
    assert len(manifest["fingerprint"]) == 16

    loaded = load_reference_manifest(tmp_path, "spk_a")
    assert loaded is not None
    assert loaded["project_id"] == "p1"
    assert loaded["clips"] == manifest["clips"]

    found = find_reference_clips(tmp_path, "spk_a")
    assert found == [Path(p) for p in manifest["clips"]]

    # A missing clip is ignored; the rest of the bank still works.
    Path(manifest["clips"][0]).unlink()
    remaining = find_reference_clips(tmp_path, "spk_a")
    assert remaining == [Path(p) for p in manifest["clips"][1:]]

    # Remove the manifest as well: the individual refNN files are discovered by name.
    next(tmp_path.glob("*_reference_manifest.json")).unlink()
    by_name = find_reference_clips(tmp_path, "spk_a")
    assert by_name == [Path(p) for p in manifest["clips"][1:]]

    for path in by_name:
        path.unlink()
    pooled_only = find_reference_clips(tmp_path, "spk_a")
    assert [p.name for p in pooled_only] == ["slug_spk_a_reference.wav"]


def test_reference_manifest_is_json_serialisable(tmp_path: Path) -> None:
    sr = 16000
    source, utterances = _two_speaker_scene(sr)
    clips = extract_reference_clips(source, utterances, "spk_a", sr, max_clip_sec=1.0)
    pooled, _ = build_reference_bank(source, utterances, "spk_a", sr)
    save_reference_bank(tmp_path, "slug", "spk_a", clips, pooled, sr)
    path = next(tmp_path.glob("*_reference_manifest.json"))
    payload = json.loads(path.read_text(encoding="utf-8"))
    # No raw numpy arrays may leak into the sidecar.
    assert all("samples" not in row for row in payload["clip_meta"])


# ---------------------------------------------------------------------------
# OpenVoice clone selection (fake converter; no model weights needed)
# ---------------------------------------------------------------------------


torch = pytest.importorskip("torch")


class _FakeData:
    sampling_rate = 16000
    filter_length = 1024
    hop_length = 256
    win_length = 1024


class _FakeHps:
    data = _FakeData()


class _FakeConverter:
    def __init__(self) -> None:
        self.hps = _FakeHps()
        self.device = "cpu"
        self.convert_taus: list[float] = []

    def extract_se(self, ref_wav_list):
        return torch.ones(1, 2, 1)

    def convert(self, audio_src_path, src_se, tgt_se, output_path=None, tau=0.3):
        self.convert_taus.append(float(tau))
        # Only tau=0.55 carries the target identity in this fake backend.
        sign = 1.0 if abs(float(tau) - 0.55) < 1e-6 else -1.0
        return np.full(2400, sign, dtype=np.float32)


def _target_embedding() -> "torch.Tensor":
    return torch.tensor([[[1.0], [0.0]]])


def _fake_embedding(_tc, samples, _sr):
    sign = 1.0 if float(np.mean(samples)) >= 0.0 else -1.0
    return torch.tensor([[[sign], [0.0]]])


@pytest.fixture()
def fake_converter(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _FakeConverter:
    converter = _FakeConverter()
    ref = tmp_path / "ref.wav"
    sf.write(str(ref), np.ones(1600, dtype=np.float32) * 0.1, 16000)

    monkeypatch.setattr(openvoice_clone, "get_converter", lambda: converter)
    monkeypatch.setattr(openvoice_clone, "get_target_se", lambda *a, **k: _target_embedding())
    monkeypatch.setattr(openvoice_clone, "_embedding_from_samples", _fake_embedding)
    openvoice_clone.reset_cache()
    return converter


def test_convert_selects_best_candidate_by_identity(fake_converter: _FakeConverter) -> None:
    clip = np.zeros(8000, dtype=np.float32)
    out = openvoice_clone.convert_to_speaker(
        clip,
        16000,
        "spk_a",
        Path("unused.wav"),
        tau=0.40,
        best_of=3,
        tau_grid=[0.20, 0.55, 0.80],
        verify=True,
        min_similarity=0.5,
    )

    assert out is not None
    assert float(np.mean(out)) > 0.9
    assert fake_converter.convert_taus == [0.20, 0.55, 0.80]
    stats = openvoice_clone.last_conversion()
    assert stats["ok"] is True
    assert stats["tau"] == 0.55
    assert stats["candidates"] == 3
    assert stats["similarity"] == pytest.approx(1.0, abs=1e-5)


def test_convert_rejects_unverified_candidate(
    fake_converter: _FakeConverter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        fake_converter,
        "convert",
        lambda *_a, **_k: np.full(2400, -1.0, dtype=np.float32),
    )
    out = openvoice_clone.convert_to_speaker(
        np.zeros(8000, dtype=np.float32),
        16000,
        "spk_a",
        Path("unused.wav"),
        tau=0.40,
        best_of=2,
        verify=True,
        min_similarity=0.5,
    )
    assert out is None
    stats = openvoice_clone.last_conversion()
    assert stats["ok"] is False
    assert stats["reason"] == "verification_failed"


def test_tau_candidates_cover_grid_and_best_of() -> None:
    assert openvoice_clone._tau_candidates(0.4, 1, None) == [0.4]
    grid = openvoice_clone._tau_candidates(0.4, 3, [0.25, 0.4, 0.55])
    assert grid == [0.25, 0.4, 0.55]
    auto = openvoice_clone._tau_candidates(0.4, 3, None)
    assert len(auto) == 3
    assert auto == sorted(auto)
    assert all(0.0 <= tau <= 1.0 for tau in auto)


def test_robust_average_rejects_outlier_and_blends_discriminative() -> None:
    good_a = torch.tensor([[[1.0], [0.0]]])
    good_b = torch.tensor([[[0.98], [0.02]]])
    outlier = torch.tensor([[[-1.0], [0.0]]])

    averaged, info = openvoice_clone._robust_average([good_a, good_b, outlier])
    assert info["clips"] == 3
    assert info["used"] == 2
    assert info["consistency"] > 0.99
    assert float(averaged.reshape(-1)[0]) > 0.99
    # The averaged embedding keeps the mean magnitude of the accepted clips.
    assert abs(float(torch.norm(averaged)) - 0.9901) < 1e-3

    disc = torch.tensor([[[0.0], [1.0]]])
    blended = openvoice_clone._blend_discriminative(averaged, disc, 0.5)
    flat = blended.reshape(-1)
    assert float(flat[0]) > 0.0
    assert float(flat[1]) > 0.0
    assert abs(float(torch.norm(blended)) - float(torch.norm(averaged))) < 1e-4

    unchanged = openvoice_clone._blend_discriminative(averaged, disc, 0.0)
    assert torch.equal(unchanged, averaged)


def test_target_embedding_cache_is_reference_fingerprint_keyed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []

    def fake_embedding_from_path(_tc, path: Path):
        calls.append(str(path))
        return torch.tensor([[[1.0], [0.0]]])

    monkeypatch.setattr(openvoice_clone, "get_converter", lambda: _FakeConverter())
    monkeypatch.setattr(openvoice_clone, "_embedding_from_path", fake_embedding_from_path)
    openvoice_clone.reset_cache()

    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    sf.write(str(a), np.zeros(1200, dtype=np.float32), 16000)
    sf.write(str(b), np.zeros(2400, dtype=np.float32), 16000)

    first = openvoice_clone.get_target_se("spk_a", [a, b])
    second = openvoice_clone.get_target_se("spk_a", [a, b])
    assert first is not None and second is not None
    assert len(calls) == 2
    assert torch.equal(first, second)

    # Adding a third clean clip changes the bank fingerprint and re-embeds.
    c = tmp_path / "c.wav"
    sf.write(str(c), np.zeros(1800, dtype=np.float32), 16000)
    openvoice_clone.get_target_se("spk_a", [a, b, c])
    assert len(calls) == 5


def test_reference_path_normalisation_deduplicates_and_skips_missing(tmp_path: Path) -> None:
    real = tmp_path / "real.wav"
    sf.write(str(real), np.zeros(800, dtype=np.float32), 16000)
    missing = tmp_path / "missing.wav"

    paths = openvoice_clone._as_paths([real, real, missing, "not-a-path"])
    assert paths == [real]
    assert openvoice_clone._as_paths(None) == []
    assert openvoice_clone._as_paths(real) == [real]
