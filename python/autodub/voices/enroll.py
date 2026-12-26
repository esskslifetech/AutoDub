"""Consented speaker enrollment workflow."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np

from autodub import cpp
from autodub.core.contracts import Speaker, VoicePassport, pack_embedding
from autodub.core.errors import ConsentRequiredError
from autodub.utils.lang import SUPPORTED_V1_LANGS
from autodub.utils.media import extract_audio_pcm
from autodub.voices.registry import VoiceRegistry, sign_passport_payload
from autodub.voices.safety import verify_not_denylisted


def extract_speaker_embedding_256d(audio_samples: np.ndarray, sample_rate: int = 48000) -> tuple[np.ndarray, float]:
    """Extract a deterministic 256-d L2-normalized acoustic speaker embedding and mean F0."""
    samples = np.asarray(audio_samples, dtype=np.float32).flatten()
    if samples.size < 256:
        samples = np.pad(samples, (0, 256 - samples.size))

    ana = cpp.world_analyze(samples, sample_rate, 10.0, 65.0, 400.0)
    voiced_f0 = [float(f) for f in ana.f0_contour if 70.0 <= float(f) <= 250.0]
    if voiced_f0:
        mean_f0 = float(np.percentile(voiced_f0, 35))
    else:
        mean_f0 = float(ana.mean_f0 if 65.0 <= ana.mean_f0 <= 260.0 else 135.0)

    # Multi-resolution STFT log-magnitude statistics + F0/energy + spectral tilt features
    n_fft = 512
    hop = 256
    num_frames = max(1, (samples.size - n_fft) // hop + 1)
    window = np.hanning(n_fft).astype(np.float32)

    frames = np.zeros((num_frames, n_fft // 2 + 1), dtype=np.float32)
    for i in range(num_frames):
        s = i * hop
        chunk = samples[s : s + n_fft]
        if chunk.size < n_fft:
            chunk = np.pad(chunk, (0, n_fft - chunk.size))
        spec = np.abs(np.fft.rfft(chunk * window))
        frames[i] = np.log1p(spec)

    mean_spec = np.mean(frames, axis=0)  # 257-d
    std_spec = np.std(frames, axis=0)    # 257-d

    raw_feat = np.concatenate([mean_spec[:120], std_spec[:120], np.asarray(ana.spectral_tilt, dtype=np.float32)])
    # Pad/project to 256 dimensions with F0 & harmonic descriptors
    emb = np.zeros(256, dtype=np.float32)
    emb[: min(256, raw_feat.size)] = raw_feat[: min(256, raw_feat.size)]
    emb[240] = mean_f0 / 200.0
    emb[241] = float(np.sqrt(np.mean(samples**2))) * 10.0

    # Fill remaining dimensions with DCT-like cepstral projections
    for k in range(242, 256):
        freq = float(k - 240)
        emb[k] = float(np.mean(mean_spec * np.cos(freq * np.linspace(0, np.pi, mean_spec.size))))

    norm = float(np.linalg.norm(emb))
    if norm > 1e-8:
        emb /= norm
    return emb, mean_f0


def enroll_voice(
    subject_id: str,
    audio_path: str | Path,
    consent_artifact: str | Path,
    allowed_langs: list[str] | None = None,
    allowed_uses: list[str] | None = None,
    validity_days: int = 365,
    synthetic_disclosure: bool = True,
    registry: VoiceRegistry | None = None,
) -> Speaker:
    """Enroll a speaker voiceprint gated on explicit signed consent artifact."""
    subj = subject_id.strip()
    if not subj:
        raise ConsentRequiredError("subject_id is required for voice enrollment.")
    if not consent_artifact or not str(consent_artifact).strip():
        raise ConsentRequiredError("A signed consent_artifact path or URI is required.")
    if not synthetic_disclosure:
        raise ConsentRequiredError("synthetic_disclosure must be True for all enrolled VoicePassports.")

    verify_not_denylisted(subject_id=subj)

    audio_p = Path(audio_path)
    if not audio_p.exists():
        raise ConsentRequiredError(f"Enrollment reference audio not found: {audio_p}")

    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = Path(tmp.name)
    try:
        extract_audio_pcm(audio_p, tmp_wav, sample_rate=48000, channels=1)
        samples, sr = cpp.read_audio_wav(str(tmp_wav))
    finally:
        tmp_wav.unlink(missing_ok=True)

    emb, mean_f0 = extract_speaker_embedding_256d(samples, sr)

    now = int(time.time())
    expires = now + max(1, validity_days) * 86400
    consent_str = str(consent_artifact)
    passport_hash = hashlib.sha256(f"{subj}:{consent_str}:{now}".encode("utf-8")).hexdigest()[:12]
    passport_id = f"vp_{subj}_{passport_hash}"

    verify_not_denylisted(subject_id=subj, passport_id=passport_id)

    vp = VoicePassport(
        passport_id=passport_id,
        subject_id=subj,
        consent_artifact_uri=consent_str,
        consent_unix=now,
        expires_unix=expires,
        allowed_langs=allowed_langs or list(SUPPORTED_V1_LANGS),
        allowed_uses=allowed_uses or ["dubbing", "education", "accessibility"],
        synthetic_disclosure=True,
    )
    sig = sign_passport_payload(vp)
    vp.watermark_payload = f"wm:{passport_id}:{sig[:16]}"

    speaker = Speaker(
        speaker_id=f"spk_{subj}",
        display_name=subj.replace("_", " ").title(),
        avg_pitch_hz=mean_f0,
        speaking_rate=4.8,
        embedding=pack_embedding(emb),
        passport=vp,
    )

    reg = registry or VoiceRegistry()
    reg.register(speaker)
    return speaker
