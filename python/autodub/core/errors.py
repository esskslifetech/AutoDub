"""Structured exception hierarchy for Auto-Dub pipeline and safety enforcement."""

from __future__ import annotations


class AutoDubError(Exception):
    """Base exception for all Auto-Dub errors."""


class ConfigError(AutoDubError):
    """Raised when configuration or language metadata is invalid."""


class StageExecutionError(AutoDubError):
    """Raised when a pipeline stage fails unrecoverably."""


class ConsentRequiredError(AutoDubError):
    """Raised when attempting voice cloning or synthesis without a valid VoicePassport."""


class ConsentExpiredError(ConsentRequiredError):
    """Raised when a VoicePassport consent record has expired."""


class SyntheticDisclosureError(ConsentRequiredError):
    """Raised when VoicePassport.synthetic_disclosure is False."""


class VoiceDenylistedError(ConsentRequiredError):
    """Raised when a speaker subject_id or passport_id is on the safety denylist."""


class LanguageNotAllowedError(ConsentRequiredError):
    """Raised when target language is not authorized in VoicePassport.allowed_langs."""


class TimelineDriftError(AutoDubError):
    """Raised when cumulative sync drift exceeds quality bar (< 100ms per 10 min)."""
