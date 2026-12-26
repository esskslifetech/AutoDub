"""Unit tests for MeaningGuard, SceneEQ, NonVerbalKeep, QC CER and LipLock budgets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import zipfile

from autodub.stages.align import ctc_viterbi_align
from autodub.stages.director import DeterministicDirector, draft_character_bible
from autodub.stages.liplock import OFFSCREEN_TOL_MS, ONSCREEN_TOL_MS, VOICEOVER_TOL_MS, tolerance_ms
from autodub.stages.meaning_guard import MeaningGuard, lexical_similarity
from autodub.stages.nonverbal import detect_nonverbal_regions, duck_dub_in_regions, region_mask
from autodub.stages.qc import character_error_rate, dtw_f0_correlation
from autodub.stages.scene_eq import add_room_send, band_energies, estimate_room_decay, match_eq
from autodub.stages.translate import PassthroughBackend
from autodub.core.config import AutoDubConfig
from autodub.core.contracts import DubProject
from autodub.voices.safety import generate_c2pa_manifest


@dataclass
class _Utt:
    utt_id: str
    start_sec: float
    end_sec: float
    text_src: str = ""
    speaker_id: str = "spk_00"


def _tone(freq: float = 180.0, seconds: float = 0.5, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    return (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


# -- MeaningGuard -----------------------------------------------------------


def test_meaning_guard_accepts_identical_and_rejects_unrelated() -> None:
    cfg = AutoDubConfig.load(profile="fast", overrides={"translate": {"meaning_guard": True}})
    guard = MeaningGuard(cfg, backend=PassthroughBackend())
    assert guard.accepts("hello world", "hello world", "en")
    assert not guard.evaluate("I don't think that's a good idea.", "banana", "es").accepted
    # Method is always reported, never disguised.
    verdict = guard.evaluate("the cat sat on the mat", "the cat sat on the mat", "es")
    assert verdict.method in ("lexical_proxy", "identical", "semantic_embedding")


def test_lexical_similarity_bounds() -> None:
    assert lexical_similarity("a b c", "a b c") == pytest.approx(1.0)
    assert lexical_similarity("", "x") == 0.0
    assert 0.0 <= lexical_similarity("the cat sat", "the dog ran") < 0.6


# -- CTC forced alignment ---------------------------------------------------


def _peaked(n_frames: int, vocab: int, peaks: dict[int, int]) -> np.ndarray:
    probs = np.full((n_frames, vocab), 0.01, dtype=np.float64)
    probs[0, 0] = 0.9
    for frame, tok in peaks.items():
        probs[frame, tok] = 0.9
    return probs / probs.sum(axis=1, keepdims=True)


def test_ctc_viterbi_recovers_token_spans() -> None:
    probs = _peaked(8, 4, {1: 1, 2: 1, 3: 1, 4: 0, 5: 2, 6: 2, 7: 2})
    spans = ctc_viterbi_align(probs, [1, 2], blank=0)
    assert [s[0] for s in spans] == [1, 2]
    assert spans[0][1:] == (1, 4)
    assert spans[1][1:] == (5, 8)


def test_ctc_viterbi_handles_repeated_tokens() -> None:
    probs = _peaked(9, 4, {1: 1, 2: 1, 3: 0, 4: 1, 5: 1, 6: 0, 7: 2, 8: 2})
    spans = ctc_viterbi_align(probs, [1, 1, 2], blank=0)
    assert [s[0] for s in spans] == [1, 1, 2]
    assert spans[0][1:] == (1, 3)
    assert spans[1][1:] == (4, 6)


def test_ctc_viterbi_accepts_logits_and_log_probs() -> None:
    probs = _peaked(6, 3, {1: 1, 2: 1, 3: 0, 4: 2, 5: 2})
    from_probs = ctc_viterbi_align(probs, [1, 2])
    from_logits = ctc_viterbi_align(np.log(probs + 1e-9) * 3.0, [1, 2])
    from_logp = ctc_viterbi_align(np.log(probs + 1e-9), [1, 2])
    assert from_probs == from_logits == from_logp


# -- Director ---------------------------------------------------------------


def test_deterministic_director_intents_and_bible() -> None:
    director = DeterministicDirector()
    assert director.tag_intent("Is that really what you want?", "") == "question"
    assert director.tag_intent("Yeah, great idea.", "") == "sarcasm"
    assert director.tag_intent("The reason is simple.", "") == "exposition"
    assert director.summarize_scene(["hello", "what?"])

    project = DubProject(project_id="p")
    for i, text in enumerate(["I can't believe it!", "I can't believe it!", "Let's go."]):
        u = project.utterances.add()
        u.utt_id = f"u{i}"
        u.text_src = text
        u.speaker_id = "spk_00"
    bible = draft_character_bible(project)
    assert "spk_00" in bible
    assert 0.0 <= bible["spk_00"].register <= 1.0


# -- NonVerbalKeep ----------------------------------------------------------


def test_nonverbal_regions_and_ducking() -> None:
    sr = 16000
    source = _tone(seconds=1.0, sr=sr)
    utts = [_Utt("u1", 0.0, 0.5, "words"), _Utt("u2", 0.5, 1.0, "")]
    regions = detect_nonverbal_regions(source, sr, utts)
    assert len(regions) == 1
    assert regions[0].start_sec == 0.5

    mask = region_mask(regions, source.size, sr, pad_ms=0.0)
    assert mask[int(0.6 * sr)]
    assert not mask[int(0.1 * sr)]

    dub = np.ones(source.size, dtype=np.float32)
    ducked = duck_dub_in_regions(dub, regions, sr, duck_db=-12.0, fade_ms=0.0)
    assert ducked[int(0.75 * sr)] < 0.3
    assert ducked[int(0.1 * sr)] == 1.0


# -- SceneEQ ----------------------------------------------------------------


def test_scene_eq_bounds_gain_and_preserves_length() -> None:
    sr = 16000
    rng = np.random.default_rng(0)
    dub = (0.05 * rng.standard_normal(sr)).astype(np.float32)
    src = (0.2 * rng.standard_normal(sr)).astype(np.float32)
    eq, gains = match_eq(dub, src, sr, max_db=3.0)
    assert eq.size == dub.size
    assert np.isfinite(eq).all()
    assert np.all(np.abs(gains) <= 3.0 + 1e-6)
    assert np.isfinite(band_energies(eq, sr)).all()


def test_room_decay_from_tail_and_send() -> None:
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    source = np.zeros(sr, dtype=np.float32)
    burst = (0.5 * np.sin(2 * np.pi * 200 * t[:2000]) * np.exp(-t[:2000] * 8)).astype(np.float32)
    source[1000:3000] += burst
    utts = [_Utt("u1", 0.0, 0.2), _Utt("u2", 0.6, 1.0)]
    t60 = estimate_room_decay(source, utts, sr)
    assert 0.1 <= t60 <= 1.2
    dub = _tone(seconds=0.5, sr=sr)
    wet = add_room_send(dub, t60, sr, wet=0.15)
    assert wet.size == dub.size
    assert np.isfinite(wet).all()


# -- TrueScore --------------------------------------------------------------


def test_character_error_rate() -> None:
    assert character_error_rate("hello world", "hello world", "en") == 0.0
    assert character_error_rate("hello world", "hello word", "en") > 0.0
    assert character_error_rate("", "extra", "en") == 1.0
    cer = character_error_rate("नमस्ते दुनिया", "नमस्ते दुनियाँ", "hi")
    assert 0.0 < cer < 0.5


def test_dtw_f0_correlation() -> None:
    f0 = np.sin(np.linspace(0, 6, 100)).astype(np.float64) * 40 + 160
    assert dtw_f0_correlation(f0, f0) > 0.9
    assert dtw_f0_correlation(np.zeros(10), np.zeros(10)) == -1.0


# -- Identity refs / burst / C2PA -------------------------------------------


def test_emotion_matched_refs_prefers_matching_delivery(tmp_path: Path) -> None:
    from autodub.voices.identity_layer import EmotionMatchedRefs, RefClip

    clips = [
        RefClip(tmp_path / "happy.wav", "happy", 0.9),
        RefClip(tmp_path / "neutral.wav", "neutral", 0.2),
        RefClip(tmp_path / "sad.wav", "sad", 0.5),
    ]
    selected = EmotionMatchedRefs.select(clips, "happy", max_clips=2)
    assert selected[0] == tmp_path / "happy.wav"
    assert selected[1] == tmp_path / "neutral.wav"


def test_accent_dial_interpolates_unit_embeddings() -> None:
    from autodub.voices.accent_dial import interpolate_embeddings

    speaker = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    carrier = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    assert np.allclose(interpolate_embeddings(speaker, carrier, 0.0), speaker)
    assert np.allclose(interpolate_embeddings(speaker, carrier, 1.0), carrier)

    mixed = interpolate_embeddings(speaker, carrier, 0.5)
    assert np.isclose(float(np.linalg.norm(mixed)), 1.0, atol=1e-5)
    assert np.isclose(mixed[0], mixed[1], atol=1e-5)
    assert np.isclose(mixed[2], 0.0, atol=1e-6)


def test_identity_layer_scene_local_reference_is_70_30(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import autodub.voices.identity_layer as identity_layer
    from autodub.voices.identity_layer import IdentityLayer, RefClip

    clips = []
    for name in ("happy_a.wav", "happy_b.wav", "sad_c.wav"):
        path = tmp_path / name
        path.write_bytes(b"")
        clips.append(path)

    unit = [
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, 1.0], dtype=np.float32),
    ]
    # Map the fake marker sample back to the clip's embedding.
    embeddings = {float(i): emb for i, emb in enumerate(unit)}

    def fake_read_wav(path: str | Path) -> tuple[np.ndarray, int]:
        index = [str(p) for p in clips].index(str(path))
        return np.full(512, float(index), dtype=np.float32), 16000

    def fake_embedding(audio: np.ndarray, _sr: int) -> tuple[np.ndarray, dict]:
        return embeddings[float(audio[0])], {}

    monkeypatch.setattr(identity_layer, "_read_wav", fake_read_wav)
    monkeypatch.setattr(
        identity_layer, "extract_speaker_embedding_256d", fake_embedding
    )

    # Only the two "happy" references form the scene-local bank.
    monkeypatch.setattr(
        identity_layer.EmotionMatchedRefs,
        "index",
        lambda self, paths: [
            RefClip(Path(p), "happy" if "happy" in Path(p).name else "sad", 0.9)
            for p in paths
        ],
    )
    monkeypatch.setattr(
        identity_layer.EmotionMatchedRefs,
        "select",
        lambda self, indexed, line_emotion, max_clips=6: [
            c.path for c in indexed if c.emotion == line_emotion
        ],
    )

    layer = IdentityLayer(sample_rate=16000)
    global_centroid = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    global_centroid /= np.linalg.norm(global_centroid)
    local_centroid = np.array([1.0, 1.0, 0.0], dtype=np.float32)
    local_centroid /= np.linalg.norm(local_centroid)
    expected = 0.7 * global_centroid + 0.3 * local_centroid
    expected /= np.linalg.norm(expected)

    adapted = layer.reference_embedding("spk", clips, emotion="happy")
    assert adapted is not None
    assert np.allclose(adapted, expected, atol=1e-5)

    plain = layer.reference_embedding("spk", clips, emotion="happy", scene_local_weight=0.0)
    assert plain is not None
    assert np.allclose(plain, global_centroid, atol=1e-5)

    # The measured identity is still cos(SE(dub), SE(ref)), not an invented MOS.
    embeddings[3.0] = expected.astype(np.float32)
    gate = layer.measure(
        np.full(512, 3.0, dtype=np.float32), "spk", clips, emotion="happy"
    )
    assert gate.cosine == pytest.approx(1.0, abs=1e-5)
    assert gate.accepted


def test_accent_dial_api_validation() -> None:
    from pydantic import ValidationError

    from autodub.api.schemas import CreateJobRequest

    req = CreateJobRequest(accent_dial=0.35)
    assert req.accent_dial == 0.35
    try:
        CreateJobRequest(accent_dial=1.5)
    except ValidationError:
        pass
    else:  # pragma: no cover
        raise AssertionError("accent_dial above 1.0 must be rejected")


def test_burst_manifest_signature_and_consent(monkeypatch: pytest.MonkeyPatch) -> None:
    from autodub.burst.worker import BurstJob, BurstSegment, consent_allows_burst

    monkeypatch.setenv("AUTODUB_BURST_SECRET", "burst-test-secret")
    job = BurstJob(
        job_id="job_1",
        engine="chatterbox-v3",
        segments=[BurstSegment("u1", "hello", "en", 1.0, "spk_00", [])],
        allowed_uses=["cloud_burst"],
    )
    job.sign()
    assert job.verify()
    assert consent_allows_burst(job.allowed_uses)
    assert not consent_allows_burst(["dubbing"])

    job.segments[0].text = "tampered"
    assert not job.verify()


def test_c2pa_manifest_is_signed_and_tamper_evident(tmp_path: Path) -> None:
    import json

    from autodub.voices.safety import verify_c2pa_manifest

    project = DubProject(project_id="proj_c2pa_v2")
    path = generate_c2pa_manifest(project, tmp_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["signature_alg"] == "HMAC-SHA256"
    assert verify_c2pa_manifest(manifest)

    manifest["assertions"][0]["data"]["actions"][0]["action"] = "tampered"
    assert not verify_c2pa_manifest(manifest)


# -- LipLock ----------------------------------------------------------------


def test_lip_tolerance_budget() -> None:
    assert tolerance_ms(0.9) == ONSCREEN_TOL_MS
    assert tolerance_ms(0.0) == OFFSCREEN_TOL_MS
    assert tolerance_ms(0.9, is_voiceover=True) == VOICEOVER_TOL_MS
    mid = tolerance_ms(0.3)
    assert OFFSCREEN_TOL_MS > mid > ONSCREEN_TOL_MS


def test_lip_sync_mode_overrides() -> None:
    # Explicit modes beat measured visibility and the voiceover flag.
    assert tolerance_ms(0.9, is_voiceover=True, mode="on_screen") == ONSCREEN_TOL_MS
    assert tolerance_ms(0.9, mode="off_screen") == OFFSCREEN_TOL_MS
    assert tolerance_ms(0.9, mode="voiceover") == VOICEOVER_TOL_MS
    # Unknown mode falls back to auto.
    assert tolerance_ms(0.9, mode="garbage") == ONSCREEN_TOL_MS
    assert tolerance_ms(0.3, mode="") == tolerance_ms(0.3)


# -- QC summary: per-track drift + perceptual budget -------------------------


def _qc_project(u1_drift_ms: float = 50.0, u2_drift_ms: float = 50.0) -> "DubProject":
    project = DubProject(project_id="qc_summary_test")
    u1 = project.utterances.add()
    u1.utt_id = "u1"
    u1.start_sec = 0.0
    u1.end_sec = 1.0
    u1.lip_visibility = 0.9  # on-screen -> 40 ms budget
    u2 = project.utterances.add()
    u2.utt_id = "u2"
    u2.start_sec = 2.0
    u2.end_sec = 3.0
    u2.lip_visibility = 0.0  # off-screen -> 120 ms budget

    def add_track(lang: str) -> None:
        track = project.tracks.add()
        track.target_lang = lang
        track.qc.identity_cosine = 0.9
        s1 = track.segments.add()
        s1.utt_id = "u1"
        s1.start_sec = u1_drift_ms / 1000.0
        s1.end_sec = 1.0
        s1.text_tgt = "hello there"
        s2 = track.segments.add()
        s2.utt_id = "u2"
        s2.start_sec = 2.0 + u2_drift_ms / 1000.0
        s2.end_sec = 3.0
        s2.text_tgt = "howdy"

    add_track("hi")
    add_track("es")
    return project


def test_qc_summary_tracks_per_track_drift_not_global() -> None:
    from autodub.stages.mux import generate_qc_summary

    # On-screen u1 at 50 ms violates its 40 ms tier even though off-screen u2
    # fits; nothing is averaged across tracks any more.
    report = generate_qc_summary(_qc_project(), max_sync_drift_ms=300.0)

    hi = report["tracks"]["hi"]
    es = report["tracks"]["es"]
    assert hi["perceptual_sync"]["violations"] == 1
    assert hi["perceptual_sync"]["within_budget"] is False
    assert es["perceptual_sync"]["violations"] == 1
    assert es["sync_drift_ms"] == pytest.approx(50.0, abs=0.01)
    assert hi["sync_drift_ms"] == pytest.approx(50.0, abs=0.01)
    # Identity is reported under its honest name, never a MOS-flavoured proxy.
    assert "identity_proxy" not in hi
    assert hi["identity_cosine"] == pytest.approx(0.9, abs=1e-3)
    assert report["sync_budget_ms"]["voiceover"] == 250.0
    assert report["status"] == "passed"


def test_qc_summary_hard_cap_flags_needs_review() -> None:
    from autodub.stages.mux import generate_qc_summary

    # Even inside the voiceover tier, drift beyond the hard cap needs review.
    project = _qc_project(u1_drift_ms=150.0, u2_drift_ms=150.0)
    report = generate_qc_summary(project, sync_mode="voiceover", max_sync_drift_ms=100.0)
    assert report["sync_cap_violations"] == 4
    assert report["needs_review"] is True
    assert report["status"] == "needs_review"
    # The same drifts fit the 250 ms voiceover tier, so the budget check alone would pass.
    for trk in report["tracks"].values():
        assert trk["perceptual_sync"]["within_budget"] is True


def test_qc_summary_voiceover_tier_reaches_budget() -> None:
    from autodub.stages.mux import generate_qc_summary

    project = _qc_project()
    report = generate_qc_summary(project, sync_mode="voiceover", max_sync_drift_ms=300.0)
    assert report["sync_budget_ms"]["mode"] == "voiceover"
    for trk in report["tracks"].values():
        assert trk["perceptual_sync"]["worst_budget_ms"] == 250.0


# -- Burst bundle Zip Slip ---------------------------------------------------


def test_burst_unpack_bundle_rejects_zip_slip(tmp_path: Path) -> None:
    import io

    from autodub.burst.worker import unpack_bundle

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        info = zipfile.ZipInfo("../../evil.txt")
        zf.writestr(info, "boom")
        zf.writestr("job.json", "{}")
    evil_zip = tmp_path / "evil.zip"
    evil_zip.write_bytes(buf.getvalue())

    with pytest.raises(ValueError, match="Zip Slip"):
        unpack_bundle(evil_zip, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()
    assert not (tmp_path / "out" / ".." / "evil.txt").resolve().exists()


def test_burst_roundtrip_bundle_unpacks(tmp_path: Path) -> None:
    from autodub.burst.worker import BurstJob, BurstSegment, make_bundle, unpack_bundle

    job = BurstJob(
        job_id="j1",
        engine="chatterbox-v3",
        segments=[BurstSegment("u1", "hello", "en", 1.0, "spk_00", [])],
        allowed_uses=["cloud_burst"],
    )
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"RIFF-fake")
    zipped = make_bundle(job, [ref], tmp_path / "bundle.zip")

    out_dir = tmp_path / "unpacked"
    unpacked_job, refs = unpack_bundle(zipped, out_dir)
    assert unpacked_job.job_id == "j1"
    assert unpacked_job.segments[0].text == "hello"
    assert (refs / "ref.wav").is_file()
