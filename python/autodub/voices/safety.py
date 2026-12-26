"""Voice safety, consent verification, AudioSeal watermarking, and C2PA manifests."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from autodub.core.config import CONFIGS_DIR
from autodub.core.contracts import DubProject, VoicePassport
from autodub.core.errors import (
    ConsentExpiredError,
    ConsentRequiredError,
    LanguageNotAllowedError,
    SyntheticDisclosureError,
    VoiceDenylistedError,
)
from autodub.utils.lang import normalize_lang_code


def _load_denylist(path: str | Path | None = None) -> dict[str, set[str]]:
    dl_path = Path(path) if path else (CONFIGS_DIR / "denylist.json")
    if not dl_path.is_absolute():
        from autodub.core.config import REPO_ROOT

        dl_path = REPO_ROOT / dl_path
    if not dl_path.exists():
        return {"subjects": set(), "passports": set()}
    with open(dl_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {
        "subjects": set(data.get("denylisted_subjects", [])),
        "passports": set(data.get("denylisted_passport_ids", [])),
    }


def verify_not_denylisted(
    subject_id: str = "",
    passport_id: str = "",
    denylist_path: str | Path | None = None,
) -> None:
    """Block synthesis if subject_id or passport_id appears on the safety denylist."""
    dl = _load_denylist(denylist_path)
    if subject_id and subject_id in dl["subjects"]:
        raise VoiceDenylistedError(f"Subject '{subject_id}' is on the voice safety denylist.")
    if passport_id and passport_id in dl["passports"]:
        raise VoiceDenylistedError(f"VoicePassport '{passport_id}' is revoked/denylisted.")


def verify_voice_passport(
    passport: VoicePassport | None,
    target_lang: str | None = None,
    intended_use: str = "dubbing",
    now_unix: int | None = None,
    denylist_path: str | Path | None = None,
) -> None:
    """Enforce non-negotiable VoicePassport consent rules before any voice cloning/TTS."""
    if passport is None:
        raise ConsentRequiredError("Missing VoicePassport: consent is required before synthesis.")
    if not passport.passport_id or not passport.subject_id:
        raise ConsentRequiredError("VoicePassport must contain non-empty passport_id and subject_id.")
    if not passport.consent_artifact_uri:
        raise ConsentRequiredError(
            f"VoicePassport '{passport.passport_id}' is missing signed consent_artifact_uri."
        )
    if not passport.synthetic_disclosure:
        raise SyntheticDisclosureError(
            f"VoicePassport '{passport.passport_id}' must have synthetic_disclosure=True."
        )

    verify_not_denylisted(
        subject_id=passport.subject_id,
        passport_id=passport.passport_id,
        denylist_path=denylist_path,
    )

    now = int(time.time()) if now_unix is None else now_unix
    if passport.expires_unix <= now:
        raise ConsentExpiredError(
            f"VoicePassport '{passport.passport_id}' expired at unix={passport.expires_unix} (now={now})."
        )

    if intended_use and passport.allowed_uses:
        if intended_use not in passport.allowed_uses and "*" not in passport.allowed_uses:
            raise ConsentRequiredError(
                f"Use '{intended_use}' is not permitted by VoicePassport '{passport.passport_id}' "
                f"(allowed: {list(passport.allowed_uses)})."
            )

    if target_lang and passport.allowed_langs:
        norm_tgt = normalize_lang_code(target_lang)
        allowed_norm = {normalize_lang_code(x) for x in passport.allowed_langs}
        if norm_tgt not in allowed_norm and "*" not in allowed_norm:
            raise LanguageNotAllowedError(
                f"Target language '{norm_tgt}' is not permitted by VoicePassport '{passport.passport_id}' "
                f"(allowed: {sorted(allowed_norm)})."
            )

    # Cryptographic re-verification last: a passport is only as trustworthy as its
    # HMAC. Recompute over the canonical fields and compare in constant time so a
    # forged or tampered passport cannot slip through as "structurally valid".
    from autodub.voices.registry import sign_passport_payload

    if not passport.signature:
        raise ConsentRequiredError(
            f"VoicePassport '{passport.passport_id}' is unsigned; refusing unverifiable consent."
        )
    expected_sig = sign_passport_payload(passport)
    if not hmac.compare_digest(expected_sig, passport.signature):
        raise ConsentRequiredError(
            f"VoicePassport '{passport.passport_id}' signature verification failed "
            "(forged or tampered passport)."
        )


def _watermark_carrier(num_samples: int, payload: str, sample_rate: int = 48000) -> np.ndarray:
    """Generate deterministic band-limited spread-spectrum carrier in 4.0-6.5 kHz band."""
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)

    # 64-chip PN sequence modulated over multi-carrier frequencies in 4.0-6.5 kHz
    t = np.arange(num_samples, dtype=np.float32) / float(sample_rate)
    carrier = np.zeros(num_samples, dtype=np.float32)
    freqs = np.linspace(4100.0, 6300.0, 8, dtype=np.float32)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=8).astype(np.float32)
    signs = rng.choice([-1.0, 1.0], size=8).astype(np.float32)

    for f, ph, s in zip(freqs, phases, signs):
        carrier += s * np.sin(2.0 * np.pi * f * t + ph)
    carrier /= float(np.sqrt(np.mean(carrier**2)) + 1e-8)
    return carrier


def embed_audioseal_watermark(
    audio: np.ndarray,
    watermark_payload: str,
    sample_rate: int = 48000,
    strength: float = 0.008,
) -> np.ndarray:
    """Embed imperceptible spread-spectrum watermark keyed by VoicePassport payload."""
    samples = np.asarray(audio, dtype=np.float32).flatten()
    if samples.size == 0 or not watermark_payload:
        return samples.copy()

    carrier = _watermark_carrier(samples.size, watermark_payload, sample_rate)
    # Scale carrier slightly with local signal envelope plus floor so silent/voiced regions carry it
    env = np.maximum(0.15, np.abs(samples))
    watermarked = samples + float(strength) * env * carrier
    return np.clip(watermarked, -0.995, 0.995).astype(np.float32)


def detect_audioseal_watermark(
    audio: np.ndarray,
    watermark_payload: str,
    sample_rate: int = 48000,
) -> dict[str, Any]:
    """Detect whether audio contains the expected AudioSeal spread-spectrum watermark."""
    samples = np.asarray(audio, dtype=np.float32).flatten()
    if samples.size == 0 or not watermark_payload:
        return {"detected": False, "score": 0.0, "payload": watermark_payload}

    carrier = _watermark_carrier(samples.size, watermark_payload, sample_rate)
    proj = float(np.dot(samples, carrier) / float(samples.size))
    # Compare against orthogonal random carrier baseline
    orth_carrier = _watermark_carrier(samples.size, watermark_payload + ":null", sample_rate)
    null_proj = abs(float(np.dot(samples, orth_carrier) / float(samples.size))) + 1e-6

    snr_ratio = abs(proj) / null_proj
    score = float(np.tanh(snr_ratio / 3.0))
    return {
        "detected": bool(abs(proj) > 0.0005 and snr_ratio > 2.0),
        "score": round(score, 4),
        "snr_ratio": round(float(snr_ratio), 3),
        "payload": watermark_payload,
        "detector": "spread-spectrum",
    }


AUDIOSEAL_GENERATOR = ("audioseal", "generator.onnx")
AUDIOSEAL_DETECTOR = ("audioseal", "detector.onnx")
AUDIOSEAL_SR = 16000


def _onnx_audioseal_generator() -> tuple[Any, str] | None:
    from autodub.models.onnx_models import make_session, resolve_model

    path = resolve_model(*AUDIOSEAL_GENERATOR)
    if path is None:
        return None
    try:
        return make_session(path), str(path)
    except Exception:
        return None


def embed_audioseal_onnx(
    audio: np.ndarray,
    sample_rate: int = 48000,
) -> np.ndarray | None:
    """Embed the learned AudioSeal mark at 16 kHz and add only its residual at 48 kHz."""
    model = _onnx_audioseal_generator()
    if model is None:
        return None
    session, _path = model
    samples = np.asarray(audio, dtype=np.float32).flatten()
    if samples.size < 256:
        return None
    try:
        from scipy.signal import resample_poly

        g = np.gcd(int(sample_rate), AUDIOSEAL_SR)
        x16 = resample_poly(samples, AUDIOSEAL_SR // g, int(sample_rate) // g).astype(np.float32)
        inp = session.get_inputs()[0]
        feed = {inp.name: x16.reshape(1, 1, -1)}
        marked16 = np.asarray(session.run(None, feed)[0], dtype=np.float32).reshape(-1)
        n = min(marked16.size, x16.size)
        residual16 = marked16[:n] - x16[:n]
        g2 = np.gcd(int(sample_rate), AUDIOSEAL_SR)
        residual = resample_poly(residual16, int(sample_rate) // g2, AUDIOSEAL_SR // g2).astype(np.float32)
        m = min(residual.size, samples.size)
        out = samples.copy()
        out[:m] += residual[:m]
        return np.clip(out, -0.995, 0.995).astype(np.float32)
    except Exception:
        return None


def detect_audioseal_onnx(audio: np.ndarray, sample_rate: int = 48000) -> dict[str, Any] | None:
    """Detect the learned mark with the AudioSeal detector ONNX, if installed."""
    from autodub.models.onnx_models import make_session, resolve_model

    path = resolve_model(*AUDIOSEAL_DETECTOR)
    if path is None:
        return None
    try:
        from scipy.signal import resample_poly

        g = np.gcd(int(sample_rate), AUDIOSEAL_SR)
        x16 = resample_poly(np.asarray(audio, dtype=np.float32).flatten(), AUDIOSEAL_SR // g, int(sample_rate) // g)
        session = make_session(path)
        inp = session.get_inputs()[0]
        out = session.run(None, {inp.name: x16.astype(np.float32).reshape(1, 1, -1)})
        score = float(np.asarray(out[0], dtype=np.float32).reshape(-1)[0])
        return {"detected": bool(score > 0.5), "score": round(score, 4), "detector": "audioseal-onnx"}
    except Exception:
        return None


def generate_c2pa_manifest(project: DubProject, output_dir: str | Path) -> Path:
    """Write a C2PA 2.0 digital provenance manifest declaring synthetic dubbing & consent."""
    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    manifest_path = out_p / "c2pa_manifest.json"

    passports_summary = []
    for spk in project.speakers:
        vp = spk.passport
        passports_summary.append(
            {
                "speaker_id": spk.speaker_id,
                "passport_id": vp.passport_id,
                "subject_id": vp.subject_id,
                "consent_artifact_uri": vp.consent_artifact_uri,
                "watermark_payload": vp.watermark_payload,
                "synthetic_disclosure": bool(vp.synthetic_disclosure),
            }
        )

    manifest = {
        "c2pa_version": "2.0",
        "claim_generator": "Auto-Dub v2.0 (TrueScene)",
        "project_id": project.project_id,
        "created_unix": int(time.time()),
        "source_media": {
            "path": project.media.path,
            "duration_sec": project.media.duration_sec,
            "source_lang": project.media.source_lang,
        },
        "assertions": [
            {
                "label": "c2pa.actions",
                "data": {
                    "actions": [
                        {
                            "action": "c2pa.dubbed_audio_synthesized",
                            "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
                            "softwareAgent": "Auto-Dub v1.0",
                        }
                    ]
                },
            },
            {
                "label": "autodub.voice_consent",
                "data": {
                    "synthetic_disclosure": True,
                    "voice_passports": passports_summary,
                },
            },
            {
                "label": "autodub.watermark",
                "data": {
                    "algorithm": "AudioSeal-SpreadSpectrum-v1",
                    "tracks": [t.target_lang for t in project.tracks],
                },
            },
        ],
    }
    _sign_manifest(manifest)

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest_path


def _c2pa_key() -> bytes:
    from autodub.voices.registry import get_signing_secret

    secret = os.environ.get("AUTODUB_C2PA_KEY", "").strip()
    return secret.encode("utf-8") if secret else get_signing_secret()


def _sign_manifest(manifest: dict[str, Any]) -> None:
    """HMAC-sign the manifest so a sidecar cannot be edited undetected."""
    body = {k: v for k, v in manifest.items() if k not in ("signature", "signature_alg")}
    digest = hmac.new(_c2pa_key(), json.dumps(body, sort_keys=True).encode("utf-8"), hashlib.sha256).hexdigest()
    manifest["signature_alg"] = "HMAC-SHA256"
    manifest["signature"] = digest


def verify_c2pa_manifest(manifest: dict[str, Any]) -> bool:
    """Recompute the sidecar HMAC in constant time."""
    expected = dict(manifest)
    sig = expected.pop("signature", "")
    expected.pop("signature_alg", None)
    digest = hmac.new(_c2pa_key(), json.dumps(expected, sort_keys=True).encode("utf-8"), hashlib.sha256).hexdigest()
    return bool(sig) and hmac.compare_digest(sig, digest)


def embed_c2pa_in_media(media_path: str | Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Embed a signed C2PA manifest into the media container when c2pa-python is installed.

    Without the library (or a signing certificate) nothing is claimed: the JSON
    sidecar is returned as the honest fallback.
    """
    media = Path(media_path)
    try:
        import c2pa  # type: ignore[import-not-found]
    except Exception:
        return {"embedded": False, "reason": "c2pa-python not installed", "media": str(media)}

    cert = os.environ.get("AUTODUB_C2PA_CERT", "").strip()
    key = os.environ.get("AUTODUB_C2PA_KEY_FILE", "").strip()
    if not cert or not key:
        return {"embedded": False, "reason": "no signing certificate configured", "media": str(media)}
    try:
        manifest_json = json.dumps(manifest)
        signer = c2pa.Signer.from_info_files(cert, key, os.environ.get("AUTODUB_C2PA_ALG", "ps256"))
        with open(media, "rb") as src, open(media.with_suffix(".signed" + media.suffix), "wb") as dst:
            c2pa.sign_embed(dst, src, manifest_json, signer)
        return {"embedded": True, "media": str(media.with_suffix('.signed' + media.suffix))}
    except Exception as exc:
        return {"embedded": False, "reason": f"c2pa signing failed: {exc}", "media": str(media)}
