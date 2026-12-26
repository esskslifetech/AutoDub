"""Local and signed VoicePassport registry."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from autodub.core.config import REPO_ROOT
from autodub.core.contracts import Speaker, VoicePassport, pack_embedding, unpack_embedding
from autodub.core.errors import ConsentRequiredError

DEFAULT_STORE_PATH = REPO_ROOT / "configs" / "voice_passports.json"
_DEMO_SIGNING_SECRET = b"autodub-demo-only-signing-key"


def is_demo_mode() -> bool:
    return os.environ.get("AUTODUB_DEMO_MODE", "").strip().lower() in ("1", "true", "yes")


def get_signing_secret() -> bytes:
    """Return the passport HMAC secret.

    ``AUTODUB_PASSPORT_SECRET`` is required. The built-in demo key is used only
    when ``AUTODUB_DEMO_MODE=1`` is explicitly set (local demo / tests).
    """
    secret = os.environ.get("AUTODUB_PASSPORT_SECRET", "").strip()
    if secret:
        return secret.encode("utf-8")
    if is_demo_mode():
        return _DEMO_SIGNING_SECRET
    raise ConsentRequiredError(
        "AUTODUB_PASSPORT_SECRET is required to sign or verify VoicePassports. "
        "Set it in the environment (AUTODUB_DEMO_MODE=1 is allowed only for the local demo)."
    )


def sign_passport_payload(passport: VoicePassport) -> str:
    """Compute HMAC-SHA256 signature over VoicePassport canonical fields."""
    canonical = (
        f"{passport.passport_id}|{passport.subject_id}|{passport.consent_artifact_uri}|"
        f"{passport.consent_unix}|{passport.expires_unix}|"
        f"{','.join(sorted(passport.allowed_langs))}|{','.join(sorted(passport.allowed_uses))}|"
        f"{int(passport.synthetic_disclosure)}"
    ).encode("utf-8")
    return hmac.new(get_signing_secret(), canonical, hashlib.sha256).hexdigest()


class VoiceRegistry:
    """Persistent store of consented VoicePassports and enrolled speaker voiceprints."""

    def __init__(self, store_path: str | Path | None = None) -> None:
        env_store = os.environ.get("AUTODUB_PASSPORT_STORE", "").strip()
        self.store_path = Path(store_path) if store_path else (Path(env_store) if env_store else DEFAULT_STORE_PATH)
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if self.store_path.exists():
            try:
                with open(self.store_path, "r", encoding="utf-8") as f:
                    self._records = json.load(f)
            except Exception:
                self._records = {}

    def _save(self) -> None:
        with open(self.store_path, "w", encoding="utf-8") as f:
            json.dump(self._records, f, indent=2)

    def register(self, speaker: Speaker) -> VoicePassport:
        vp = speaker.passport
        sig = sign_passport_payload(vp)
        vp.signature = sig
        if not vp.watermark_payload:
            vp.watermark_payload = f"wm:{vp.passport_id}:{sig[:16]}"
        emb = unpack_embedding(speaker.embedding)
        self._records[vp.subject_id] = {
            "speaker_id": speaker.speaker_id or f"spk_{vp.subject_id}",
            "subject_id": vp.subject_id,
            "display_name": speaker.display_name or vp.subject_id,
            "avg_pitch_hz": float(speaker.avg_pitch_hz or 160.0),
            "speaking_rate": float(speaker.speaking_rate or 4.8),
            "embedding": emb.tolist(),
            "passport": {
                "passport_id": vp.passport_id,
                "subject_id": vp.subject_id,
                "consent_artifact_uri": vp.consent_artifact_uri,
                "consent_unix": int(vp.consent_unix),
                "expires_unix": int(vp.expires_unix),
                "allowed_langs": list(vp.allowed_langs),
                "allowed_uses": list(vp.allowed_uses),
                "watermark_payload": vp.watermark_payload,
                "synthetic_disclosure": bool(vp.synthetic_disclosure),
                "signature": sig,
            },
        }
        self._save()
        return vp

    def get_speaker(self, subject_or_speaker_id: str) -> Speaker | None:
        rec = self._records.get(subject_or_speaker_id)
        if rec is None:
            for v in self._records.values():
                if v.get("speaker_id") == subject_or_speaker_id or v["passport"].get("passport_id") == subject_or_speaker_id:
                    rec = v
                    break
        if rec is None:
            return None

        p = rec["passport"]
        vp = VoicePassport(
            passport_id=p["passport_id"],
            subject_id=p["subject_id"],
            consent_artifact_uri=p["consent_artifact_uri"],
            consent_unix=int(p["consent_unix"]),
            expires_unix=int(p["expires_unix"]),
            allowed_langs=list(p["allowed_langs"]),
            allowed_uses=list(p["allowed_uses"]),
            watermark_payload=p["watermark_payload"],
            synthetic_disclosure=bool(p["synthetic_disclosure"]),
            signature=p.get("signature", ""),
        )
        emb = np.asarray(rec["embedding"], dtype=np.float32)
        return Speaker(
            speaker_id=rec["speaker_id"],
            display_name=rec["display_name"],
            avg_pitch_hz=float(rec["avg_pitch_hz"]),
            speaking_rate=float(rec["speaking_rate"]),
            embedding=pack_embedding(emb),
            passport=vp,
        )

    def list_passports(self) -> list[dict[str, Any]]:
        return list(self._records.values())
