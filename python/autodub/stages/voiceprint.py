"""Stage 7: Voiceprint Extraction, Original Video Voice Processing & VoicePassport Consent Gate."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autodub.core.config import AutoDubConfig
from autodub.core.contracts import DubProject
from autodub.core.errors import ConsentRequiredError
from autodub.models.loader import ModelResidencyManager
from autodub.voices.character_trainer import process_and_memorize_video_voices
from autodub.voices.registry import VoiceRegistry
from autodub.voices.safety import verify_voice_passport


def compute_identity_cosine(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Honest cosine identity between two 256-d speaker embeddings.

    No MOS mapping: a cosine is a cosine. Human MOS comes from the ABX panel.
    """
    a = np.asarray(emb_a, dtype=np.float32).flatten()
    b = np.asarray(emb_b, dtype=np.float32).flatten()
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.clip(np.dot(a / na, b / nb), -1.0, 1.0))


def run_voiceprint(
    project: DubProject,
    config: AutoDubConfig,
    voice_selection: str = "auto",
    registry: VoiceRegistry | None = None,
    source_samples: np.ndarray | None = None,
    work_dir: Path | None = None,
) -> DubProject:
    """Process original video voices first, memorize speaker identity/pitch/behavior, and verify VoicePassport consent."""
    ModelResidencyManager.instance().acquire("ecapa-tdnn")
    reg = registry or VoiceRegistry()
    require_passport = bool(config.get("voiceprint", "require_consent_passport", True))

    if source_samples is not None and source_samples.size > 0 and work_dir is not None:
        process_and_memorize_video_voices(project, source_samples, work_dir, config=config)

    target_langs = [t.target_lang for t in project.tracks]

    for spk in project.speakers:
        if not spk.passport.passport_id:
            lookup_key = spk.speaker_id if voice_selection == "auto" else voice_selection
            enrolled = reg.get_speaker(lookup_key) or reg.get_speaker("auto")
            if enrolled is None:
                raise ConsentRequiredError(
                    f"No consented VoicePassport found in registry for speaker '{spk.speaker_id}' "
                    f"(voice='{voice_selection}'). Run `autodub enroll` first."
                )
            spk.passport.CopyFrom(enrolled.passport)
            # Identity is measured, never blended: keep the voice measured from the
            # source video when present; the enrolled bank is only a fallback.
            if not spk.embedding:
                spk.embedding = enrolled.embedding

        if require_passport:
            denylist_path = config.get("safety", "denylist_path", "configs/denylist.json")
            if not target_langs:
                verify_voice_passport(
                    spk.passport, target_lang=None, intended_use="dubbing", denylist_path=denylist_path
                )
            else:
                for lang in target_langs:
                    verify_voice_passport(
                        spk.passport,
                        target_lang=lang,
                        intended_use="dubbing",
                        denylist_path=denylist_path,
                    )

    return project
