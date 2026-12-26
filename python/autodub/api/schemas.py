"""Pydantic v2 API schemas <-> Protobuf DubProject bridge."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class CreateJobRequest(BaseModel):
    input_path: str | None = Field(
        default=None,
        description="Workspace path to source video/audio. If omitted, uses built-in demo studio video.",
    )
    source_lang: str = Field(default="en", description="Source language BCP-47 code.")
    target_langs: list[str] = Field(
        default_factory=lambda: ["hi", "es", "ja"],
        description="Target language codes (e.g. ['hi', 'es', 'ja']).",
    )
    voice: str = Field(default="auto", description="Enrolled voice subject_id or 'auto'.")
    quality: str = Field(default="fast", description="Profile: 'fast', 'quality', or 'realtime'.")
    output_dir: str | None = Field(default=None, description="Optional custom output directory.")
    glossary: dict[str, str] | None = Field(default=None, description="Optional term glossary.")
    register_dial: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Register dial: 0 formal .. 1 street."
    )
    accent_dial: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="AccentDial: interpolate timbre toward the carrier accent (experimental).",
    )


class AbxVoteRequest(BaseModel):
    job_id: str = Field(..., description="Job/project the ABX test belongs to.")
    target_lang: str = Field(..., description="Target language of the dub.")
    utt_id: str = Field(default="", description="Optional utterance under test.")
    choice: str = Field(..., description="'A' | 'B' | 'tie' | 'X=A' | 'X=B'")
    reference: str = Field(default="source", description="What A and B were.")
    rater: str = Field(default="anonymous", description="Rater identifier.")


class JobStatusResponse(BaseModel):
    job_id: str
    project_id: str
    status: str
    stage: str
    progress: float
    rtf: float
    message: str = ""
    target_langs: list[str] = Field(default_factory=list)
    output_dir: str = ""
    created_unix: int = 0
    artifacts: dict[str, Any] = Field(default_factory=dict)


class EnrollVoiceRequest(BaseModel):
    subject_id: str = Field(..., description="Unique subject identifier (e.g., 'alice').")
    audio_path: str | None = Field(
        default=None,
        description="Path to reference voice WAV. If omitted in UI demo, generates a reference clip.",
    )
    consent_artifact_uri: str = Field(
        ...,
        description="Signed consent artifact path or URI (e.g., 'consent://alice_signed_2026.pdf').",
    )
    allowed_langs: list[str] = Field(
        default_factory=lambda: ["en", "hi", "es", "fr", "de", "ja", "zh", "ar", "pt", "ko", "id", "ta", "te", "bn"]
    )
    allowed_uses: list[str] = Field(default_factory=lambda: ["dubbing", "education", "accessibility"])
    synthetic_disclosure: bool = Field(default=True)


class VoicePassportResponse(BaseModel):
    passport_id: str
    subject_id: str
    speaker_id: str
    avg_pitch_hz: float
    consent_artifact_uri: str
    consent_unix: int
    expires_unix: int
    allowed_langs: list[str]
    allowed_uses: list[str]
    watermark_payload: str
    synthetic_disclosure: bool


class TimelinePatchRequest(BaseModel):
    target_lang: str = Field(..., description="Target language track code (e.g., 'hi').")
    utt_id: str = Field(..., description="Utterance ID to patch (e.g., 'utt_001').")
    action: str = Field(
        default="resynth",
        description="Action: 'retranslate' | 'resynth' | 'accept'",
    )
    text_tgt: str | None = Field(default=None, description="Updated target translation text.")
    start_sec: float | None = Field(default=None, description="Optional adjusted start_sec.")
    end_sec: float | None = Field(default=None, description="Optional adjusted end_sec.")
