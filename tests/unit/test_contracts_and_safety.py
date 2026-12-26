"""Unit tests for timeline.proto contracts, VoicePassport consent gate, AudioSeal, and C2PA."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from autodub.core.contracts import (
    DubProject,
    MediaInfo,
    Speaker,
    VoicePassport,
    dict_to_project,
    pack_embedding,
    project_to_dict,
    unpack_embedding,
)
from autodub.core.errors import (
    ConsentExpiredError,
    ConsentRequiredError,
    LanguageNotAllowedError,
    SyntheticDisclosureError,
    VoiceDenylistedError,
)
from autodub.voices.registry import sign_passport_payload
from autodub.voices.safety import (
    detect_audioseal_watermark,
    embed_audioseal_watermark,
    generate_c2pa_manifest,
    verify_voice_passport,
)


def _make_valid_passport() -> VoicePassport:
    now = int(time.time())
    vp = VoicePassport(
        passport_id="vp_unit_test_01",
        subject_id="speaker_alice",
        consent_artifact_uri="consent://signed/alice_2026.pdf",
        consent_unix=now - 3600,
        expires_unix=now + 86400 * 30,
        allowed_langs=["en", "hi", "es", "ja"],
        allowed_uses=["dubbing", "education"],
        watermark_payload="wm:vp_unit_test_01:abcdef0123456789",
        synthetic_disclosure=True,
    )
    vp.signature = sign_passport_payload(vp)
    return vp


def test_embedding_pack_unpack_roundtrip() -> None:
    rng = np.random.default_rng(42)
    vec = rng.standard_normal(256).astype(np.float32)
    packed = pack_embedding(vec)
    assert len(packed) == 256 * 4
    unpacked = unpack_embedding(packed)
    assert unpacked.shape == (256,)
    assert np.isclose(np.linalg.norm(unpacked), 1.0, atol=1e-5)


def test_protobuf_json_roundtrip() -> None:
    proj = DubProject(
        project_id="proj_test_123",
        media=MediaInfo(path="/tmp/in.mp4", sample_rate=48000, channels=1, duration_sec=10.5, fps=30.0, source_lang="en"),
    )
    proj.speakers.append(
        Speaker(
            speaker_id="spk_00",
            display_name="Alice",
            avg_pitch_hz=175.0,
            speaking_rate=4.9,
            passport=_make_valid_passport(),
        )
    )
    as_dict = project_to_dict(proj)
    restored = dict_to_project(as_dict)
    assert restored.project_id == "proj_test_123"
    assert restored.speakers[0].passport.passport_id == "vp_unit_test_01"
    assert restored.speakers[0].passport.synthetic_disclosure is True


def test_voice_passport_consent_gates() -> None:
    vp = _make_valid_passport()
    verify_voice_passport(vp, target_lang="hi", intended_use="dubbing")

    # 1. Missing passport
    with pytest.raises(ConsentRequiredError):
        verify_voice_passport(None, target_lang="hi")

    # 2. synthetic_disclosure = False must fail
    vp_no_disc = _make_valid_passport()
    vp_no_disc.synthetic_disclosure = False
    with pytest.raises(SyntheticDisclosureError):
        verify_voice_passport(vp_no_disc, target_lang="hi")

    # 3. Expired consent must fail
    vp_exp = _make_valid_passport()
    vp_exp.expires_unix = int(time.time()) - 10
    with pytest.raises(ConsentExpiredError):
        verify_voice_passport(vp_exp, target_lang="hi")

    # 4. Disallowed target language must fail
    with pytest.raises(LanguageNotAllowedError):
        verify_voice_passport(vp, target_lang="de")

    # 5. Denylisted subject must fail
    vp_deny = _make_valid_passport()
    vp_deny.subject_id = "blocked_celebrity_voice"
    vp_deny.signature = sign_passport_payload(vp_deny)
    with pytest.raises(VoiceDenylistedError):
        verify_voice_passport(vp_deny, target_lang="hi")

    # 6. Tampered fields invalidate the HMAC (forged passport hole is closed)
    vp_tampered = _make_valid_passport()
    vp_tampered.expires_unix += 86400 * 365
    with pytest.raises(ConsentRequiredError):
        verify_voice_passport(vp_tampered, target_lang="hi")

    # 7. Unsigned passports are rejected outright
    vp_unsigned = _make_valid_passport()
    vp_unsigned.signature = ""
    with pytest.raises(ConsentRequiredError):
        verify_voice_passport(vp_unsigned, target_lang="hi")


def test_audioseal_watermark_embed_and_detect(tmp_path: Path) -> None:
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    clean_audio = 0.35 * np.sin(2.0 * np.pi * 180.0 * t).astype(np.float32)
    payload = "wm:vp_unit_test_01:abcdef0123456789"

    watermarked = embed_audioseal_watermark(clean_audio, payload, sample_rate=sr, strength=0.008)
    det = detect_audioseal_watermark(watermarked, payload, sample_rate=sr)
    assert det["detected"] is True
    # The detector reports its measured score; no hardcoded quality floor.
    assert 0.0 < det["score"] < 1.0
    assert det["snr_ratio"] > 2.0

    proj = DubProject(project_id="proj_c2pa")
    proj.speakers.append(Speaker(speaker_id="spk_00", passport=_make_valid_passport()))
    manifest_path = generate_c2pa_manifest(proj, tmp_path)
    assert manifest_path.exists()
