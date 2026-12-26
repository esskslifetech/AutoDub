"""Stage 8: Video-Pitch-Locked & Contour-Matched Synthesis Conditioning.

Public API
==========
run_tts(project, work_dir, config)
    -> (project, synth_buffers, l2_flags)

    Mutates each segment's ``synth_duration_sec`` and may promote
    ``fit_strategy`` from FIT_NONE to FIT_DURATION when L2 time-fit ran.

    ``synth_buffers`` maps ``(target_lang, utt_id)`` to **owned** mono
    float32 PCM. Callers may mutate returned arrays; this module will not
    alias them to an internal cache afterwards.

synthesize_segment_with_l2(...)
    -> (audio, used_l2)

    espeak-ng / harmonic fallback used when the neural carrier misses.

NEURAL_VOICE_MAP
    lang-code -> (male_voice, female_voice) for edge-tts.

Side effects (isolated)
-----------------------
* Reads ``voices/voice_identity_memory.json`` and ``source_norm_48k.wav``.
* Writes under ``{work_dir}/neural_tts_cache``, ``rvc_cache``, ``tts_ledger.json``.
* Optional isolated subprocess: ``python -m autodub.rvc.worker``.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Final, TypeAlias

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from autodub import cpp
from autodub.core.config import AutoDubConfig
from autodub.core.contracts import DubProject, FitStrategy
from autodub.models.loader import ModelResidencyManager
from autodub.voices import openvoice_clone
from autodub.utils.lang import get_lang_metadata, normalize_lang_code
from autodub.utils.text import count_phonemes
from autodub.voices.character_trainer import (
    get_speaker_profile,
    lock_utterance_pitch_and_contour_to_video,
    measure_true_f0_contour,
)

__all__ = [
    "NEURAL_VOICE_MAP",
    "STAGE_ALGO_VERSION",
    "DubMood",
    "PitchProfile",
    "QualityScore",
    "TtsSettings",
    "TtsTelemetry",
    "analyze_synth_quality",
    "describe_clip",
    "run_tts",
    "synthesize_segment_with_l2",
]

_LOG = logging.getLogger(__name__)

AudioBuffer: TypeAlias = NDArray[np.float32]
LangUttKey: TypeAlias = tuple[str, str]

# ---------------------------------------------------------------------------
# Hardcoded defaults (soft-overridable via AutoDubConfig section "tts")
# ---------------------------------------------------------------------------

STAGE_ALGO_VERSION: Final[str] = "8.1.0"

DEFAULT_SAMPLE_RATE: Final[int] = 48_000
MIN_WINDOW_SEC: Final[float] = 0.15
NEURAL_MIN_WINDOW_SEC: Final[float] = 0.30
MIN_USEFUL_SEC: Final[float] = 0.08

SILENCE_THRESHOLD_DB: Final[float] = -44.0
SILENCE_PAD_SEC: Final[float] = 0.010
INTERNAL_HOP_SEC: Final[float] = 0.010
COMPACT_AFTER_SEC: Final[float] = 0.090
COMPACT_KEEP_SEC: Final[float] = 0.055
MIN_COMPACT_AUDIO_SEC: Final[float] = 0.45

DEFAULT_F0_HZ: Final[float] = 160.0
MISSING_SPEAKER_F0_HZ: Final[float] = 135.0
FEMALE_F0_CUTOFF_HZ: Final[float] = 230.0
MIN_VALID_F0_HZ: Final[float] = 50.0

PHONEMES_PER_SEC: Final[float] = 11.2
ESPEAK_PITCH_LO: Final[int] = 18
ESPEAK_PITCH_HI: Final[int] = 88
ESPEAK_WPM_LO: Final[int] = 135
ESPEAK_WPM_HI: Final[int] = 220
ESPEAK_TIMEOUT_SEC: Final[float] = 12.0

NEURAL_CONCURRENCY: Final[int] = 16
EDGE_TTS_TIMEOUT_SEC: Final[float] = 14.0
EDGE_TTS_RETRIES: Final[int] = 2
CIRCUIT_FAIL_THRESHOLD: Final[int] = 8
CIRCUIT_COOLDOWN_SEC: Final[float] = 20.0

L2_MIN_SCALE: Final[float] = 0.80
L2_MAX_SCALE: Final[float] = 1.25
FIT_LONG_TRIGGER: Final[float] = 1.06
FIT_LONG_TARGET: Final[float] = 1.02
FIT_LONG_SCALE: tuple[float, float] = (0.88, 0.98)
FIT_SHORT_TRIGGER: Final[float] = 0.86
FIT_SHORT_TARGET: Final[float] = 0.94
FIT_SHORT_SCALE: tuple[float, float] = (1.04, 1.16)

RVC_BATCH_SIZE: Final[int] = 4
RVC_BATCH_TIMEOUT_SEC: Final[float] = 240.0
RVC_ATTEMPTS: Final[int] = 3
FFMPEG_TIMEOUT_SEC: Final[float] = 30.0
MICRO_FADE_MS: Final[float] = 2.0
LOUDNESS_CEILING: Final[float] = 0.89
PITCH_SHIFT_RATIO_RANGE: tuple[float, float] = (0.72, 1.38)

CACHE_MP3_MIN_BYTES: Final[int] = 256
CACHE_WAV_MIN_BYTES: Final[int] = 512
RVC_OUT_MIN_BYTES: Final[int] = 1024

LANG_BASE_WPM: Final[dict[str, int]] = {
    "en": 175, "es": 190, "ja": 160, "zh": 165, "de": 165, "fr": 170,
    "hi": 170, "ko": 160, "ar": 165, "ru": 170, "pt": 180, "it": 185,
    "tr": 170, "id": 175,
}

NEURAL_VOICE_MAP: dict[str, tuple[str, str]] = {
    "en": ("en-US-ChristopherNeural", "en-US-JennyNeural"),
    "hi": ("hi-IN-MadhurNeural", "hi-IN-SwaraNeural"),
    "es": ("es-ES-AlvaroNeural", "es-ES-ElviraNeural"),
    "fr": ("fr-FR-HenriNeural", "fr-FR-DeniseNeural"),
    "de": ("de-DE-ConradNeural", "de-DE-KatjaNeural"),
    "ja": ("ja-JP-KeitaNeural", "ja-JP-NanamiNeural"),
    "ar": ("ar-SA-HamedNeural", "ar-SA-ZariyahNeural"),
    "pt": ("pt-BR-AntonioNeural", "pt-BR-FranciscaNeural"),
    "ru": ("ru-RU-DmitryNeural", "ru-RU-SvetlanaNeural"),
    "ko": ("ko-KR-InJoonNeural", "ko-KR-SunHiNeural"),
    "zh": ("zh-CN-YunxiNeural", "zh-CN-XiaoxiaoNeural"),
    "it": ("it-IT-DiegoNeural", "it-IT-ElsaNeural"),
    "tr": ("tr-TR-AhmetNeural", "tr-TR-EmelNeural"),
    "id": ("id-ID-ArdiNeural", "id-ID-GadisNeural"),
}


class DubMood(str, Enum):
    """Soft speaking-style bias applied on top of window-calibrated rate."""

    NATURAL = "natural"
    CINEMATIC = "cinematic"
    DOCUMENTARY = "documentary"
    ANIME = "anime"
    NEWS = "news"

    @classmethod
    def parse(cls, value: Any) -> DubMood:
        key = str(value or cls.NATURAL.value).strip().lower()
        for mood in cls:
            if mood.value == key:
                return mood
        return cls.NATURAL

    @property
    def rate_bias(self) -> int:
        return {
            DubMood.NATURAL: 0,
            DubMood.CINEMATIC: -3,
            DubMood.DOCUMENTARY: -1,
            DubMood.ANIME: 3,
            DubMood.NEWS: 2,
        }[self]


# ---------------------------------------------------------------------------
# Value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PitchProfile:
    f0_med: float
    f0_start: float
    f0_end: float
    f0_slope: float = 0.0
    f0_std: float = 8.0
    rms_db: float = -22.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "f0_med": float(self.f0_med),
            "f0_start": float(self.f0_start),
            "f0_end": float(self.f0_end),
            "f0_slope": float(self.f0_slope),
            "f0_std": float(self.f0_std),
            "rms_db": float(self.rms_db),
        }

    @classmethod
    def from_mapping(
        cls,
        data: Mapping[str, Any] | None,
        *,
        fallback: PitchProfile | None = None,
    ) -> PitchProfile:
        base = fallback or cls(
            f0_med=DEFAULT_F0_HZ,
            f0_start=DEFAULT_F0_HZ,
            f0_end=DEFAULT_F0_HZ,
        )
        if not data:
            return base

        def _f(name: str, default: float) -> float:
            try:
                return float(data[name])  # type: ignore[index]
            except (KeyError, TypeError, ValueError):
                return default

        return cls(
            f0_med=_f("f0_med", base.f0_med),
            f0_start=_f("f0_start", base.f0_start),
            f0_end=_f("f0_end", base.f0_end),
            f0_slope=_f("f0_slope", base.f0_slope),
            f0_std=_f("f0_std", base.f0_std),
            rms_db=_f("rms_db", base.rms_db),
        )

    @classmethod
    def from_speaker(cls, speaker_id: str) -> PitchProfile:
        fdef = _speaker_f0_default(speaker_id)
        return cls(f0_med=fdef, f0_start=fdef, f0_end=fdef)


@dataclass(frozen=True, slots=True)
class QualityScore:
    duration_ratio: float
    silence_ratio: float
    peak: float
    rms_db: float
    tightness: float

    @property
    def grade(self) -> str:
        if self.tightness >= 0.92 and self.silence_ratio < 0.28:
            return "A"
        if self.tightness >= 0.82:
            return "B"
        if self.tightness >= 0.70:
            return "C"
        return "D"


@dataclass(frozen=True, slots=True)
class TtsSettings:
    sample_rate: int
    work_dir: Path
    min_scale: float
    max_scale: float
    use_neural: bool
    character_rvc: bool
    apply_contour_lock: bool
    speaker_pitch_lock: bool
    speaker_pitch_max_semitones: float
    match_video_loudness: bool
    compact_internal_silence: bool
    silence_threshold_db: float
    neural_concurrency: int
    edge_timeout_sec: float
    max_neural_retries: int
    rvc_batch_size: int
    rvc_batch_timeout_sec: float
    write_scorecard: bool
    dub_mood: DubMood
    base_wpm_override: int | None
    neural_voice_map: Mapping[str, Sequence[str]] | None
    micro_fade_ms: float

    @classmethod
    def from_sources(
        cls,
        project: DubProject,
        work_dir: Path,
        config: AutoDubConfig | None,
    ) -> TtsSettings:
        cues_path = Path(project.media.path).with_suffix(".cues.json")
        neural_default = not cues_path.exists()
        use_neural = bool(_tts_get(config, "use_neural_tts", neural_default))
        # With real OpenVoice timbre cloning active, per-utterance contour splicing is what
        # makes a character's voice jump line to line, so lock register once per speaker.
        clone_active = bool(
            use_neural
            and _tts_get(config, "openvoice_clone", True)
            and openvoice_clone.available()
        )
        return cls(
            sample_rate=int(project.media.sample_rate or DEFAULT_SAMPLE_RATE),
            work_dir=work_dir,
            min_scale=_cfg_float(config, "l2_duration_control_min_scale", L2_MIN_SCALE, 0.50, 1.0),
            max_scale=_cfg_float(config, "l2_duration_control_max_scale", L2_MAX_SCALE, 1.0, 1.80),
            use_neural=use_neural,
            character_rvc=bool(_tts_get(config, "character_rvc", False)),
            apply_contour_lock=bool(_tts_get(config, "apply_video_contour_lock", True)),
            speaker_pitch_lock=bool(
                _tts_get(config, "speaker_pitch_lock", True)
            )
            and clone_active,
            # Default to NO engine pitch guessing when a real clone carries the voice: register
            # estimates on short synthetic clips are unreliable (measured spread of >200 cent on
            # the same clip set), so shifting based on them introduced the very wobble we removed.
            # Raise this only to bias a speaker's register, e.g. 2.0.
            speaker_pitch_max_semitones=_cfg_float(
                config, "speaker_pitch_max_semitones", 0.0, 0.0, 12.0
            ),
            match_video_loudness=bool(_tts_get(config, "match_video_loudness", True)),
            compact_internal_silence=bool(_tts_get(config, "compact_internal_silence", True)),
            silence_threshold_db=_cfg_float(
                config, "silence_threshold_db", SILENCE_THRESHOLD_DB, -80.0, -12.0
            ),
            neural_concurrency=int(
                _cfg_float(config, "neural_concurrency", float(NEURAL_CONCURRENCY), 1, 32)
            ),
            edge_timeout_sec=_cfg_float(
                config, "edge_tts_timeout_sec", EDGE_TTS_TIMEOUT_SEC, 4.0, 60.0
            ),
            max_neural_retries=int(
                _cfg_float(config, "edge_tts_retries", float(EDGE_TTS_RETRIES), 1, 5)
            ),
            rvc_batch_size=int(_cfg_float(config, "rvc_batch_size", float(RVC_BATCH_SIZE), 1, 12)),
            rvc_batch_timeout_sec=_cfg_float(
                config, "rvc_batch_timeout_sec", RVC_BATCH_TIMEOUT_SEC, 30.0, 1800.0
            ),
            write_scorecard=bool(_tts_get(config, "write_scorecard", True)),
            dub_mood=DubMood.parse(_tts_get(config, "dub_mood", DubMood.NATURAL.value)),
            base_wpm_override=_optional_int(_tts_get(config, "base_wpm", None)),
            neural_voice_map=_optional_voice_map(_tts_get(config, "neural_voice_map", None)),
            micro_fade_ms=_cfg_float(config, "micro_fade_ms", MICRO_FADE_MS, 0.0, 12.0),
        )


@dataclass(slots=True)
class TtsTelemetry:
    neural_ok: int = 0
    cache_hits: int = 0
    espeak_ok: int = 0
    harmonic_ok: int = 0
    rvc_ok: int = 0
    l2_applied: int = 0
    contour_locked: int = 0
    loudness_matched: int = 0
    failures: int = 0
    started_mono: float = field(default_factory=time.perf_counter)

    def as_dict(self) -> dict[str, Any]:
        return {
            "neural_ok": self.neural_ok,
            "cache_hits": self.cache_hits,
            "espeak_ok": self.espeak_ok,
            "harmonic_ok": self.harmonic_ok,
            "rvc_ok": self.rvc_ok,
            "l2_applied": self.l2_applied,
            "contour_locked": self.contour_locked,
            "loudness_matched": self.loudness_matched,
            "failures": self.failures,
            "elapsed_sec": round(time.perf_counter() - self.started_mono, 3),
            "algo": STAGE_ALGO_VERSION,
        }


@dataclass(frozen=True, slots=True)
class _NeuralTask:
    lang: str
    utt_id: str
    speaker_id: str
    text: str
    voice: str
    rate: str
    pitch: str
    mp3_path: Path
    raw_wav_path: Path
    used_l2: bool
    window_sec: float


@dataclass(slots=True)
class _CircuitBreaker:
    failures: int = 0
    opened_at: float = 0.0
    threshold: int = CIRCUIT_FAIL_THRESHOLD
    cooldown_sec: float = CIRCUIT_COOLDOWN_SEC
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def allow(self) -> bool:
        with self._lock:
            if self.failures < self.threshold:
                return True
            return (time.monotonic() - self.opened_at) >= self.cooldown_sec

    def ok(self) -> None:
        with self._lock:
            self.failures = 0
            self.opened_at = 0.0

    def fail(self) -> None:
        with self._lock:
            self.failures += 1
            if self.failures >= self.threshold:
                self.opened_at = time.monotonic()
                _LOG.warning(
                    "Neural TTS circuit opened after %d failures; cooling %.0fs",
                    self.failures,
                    self.cooldown_sec,
                )


# ---------------------------------------------------------------------------
# Config / small pure helpers
# ---------------------------------------------------------------------------


def _tts_get(config: AutoDubConfig | None, key: str, default: Any) -> Any:
    if config is None:
        return default
    try:
        return config.get("tts", key, default)
    except Exception:
        return default


def _cfg_float(
    config: AutoDubConfig | None,
    key: str,
    default: float,
    lo: float,
    hi: float,
) -> float:
    try:
        val = float(_tts_get(config, key, default))
    except (TypeError, ValueError):
        val = default
    return float(min(hi, max(lo, val)))


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_voice_map(value: Any) -> Mapping[str, Sequence[str]] | None:
    if not isinstance(value, Mapping):
        return None
    out: dict[str, tuple[str, str]] = {}
    for lang, pair in value.items():
        if isinstance(pair, Sequence) and not isinstance(pair, (str, bytes)) and len(pair) >= 2:
            out[str(lang)] = (str(pair[0]), str(pair[1]))
    return out or None


def _speaker_f0_default(speaker_id: str) -> float:
    try:
        spec = get_speaker_profile(speaker_id)
        fdef = float(spec["f0_default"])
        if fdef > MIN_VALID_F0_HZ:
            return fdef
    except Exception:
        _LOG.debug("speaker profile missing for %s", speaker_id, exc_info=True)
    return MISSING_SPEAKER_F0_HZ


def _resolve_pitch_hz(spk: Any, speaker_id: str, default: float) -> float:
    avg = float(getattr(spk, "avg_pitch_hz", 0.0) or 0.0) if spk is not None else 0.0
    if avg > MIN_VALID_F0_HZ:
        return avg
    fdef = _speaker_f0_default(speaker_id)
    return fdef if fdef > MIN_VALID_F0_HZ else default


def _utterance_window_sec(utt: Any, seg: Any, *, floor: float) -> float:
    if utt is not None:
        return max(floor, float(utt.end_sec - utt.start_sec))
    if seg is not None:
        return max(floor, float(seg.end_sec - seg.start_sec))
    return floor


def _tts_text(text: str | None, fallback: str = "") -> str:
    raw = text or ""
    cleaned = "".join(
        ch for ch in raw.replace("\x00", " ") if ch.isprintable() or ch.isspace()
    )
    cleaned = " ".join(cleaned.split())
    return cleaned if cleaned else fallback


def _phoneme_count(text: str, lang: str) -> int:
    try:
        n = int(count_phonemes(text, lang))
    except Exception:
        n = max(1, len(text) // 3)
    return max(4, n)


def _base_wpm(lang: str, override: int | None) -> int:
    if override is not None:
        return int(np.clip(override, ESPEAK_WPM_LO, ESPEAK_WPM_HI))
    return int(LANG_BASE_WPM.get(lang, 175))


def _voice_pair(
    lang: str,
    extra: Mapping[str, Sequence[str]] | None,
) -> tuple[str, str]:
    if extra and lang in extra:
        pair = extra[lang]
        return str(pair[0]), str(pair[1])
    return NEURAL_VOICE_MAP.get(lang, NEURAL_VOICE_MAP["en"])


def _call_flexible(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke ``fn`` dropping kwargs the implementation does not accept."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(*args, **kwargs)
    names = list(sig.parameters)
    filled = set(names[: len(args)])
    accepted = {
        name
        for name, p in sig.parameters.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    filtered = {k: v for k, v in kwargs.items() if k in accepted and k not in filled}
    return fn(*args, **filtered)


def _autodub_pythonpath() -> str:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "autodub" / "__init__.py").is_file():
            return str(parent)
        src = parent / "src" / "autodub" / "__init__.py"
        if src.is_file():
            return str(parent / "src")
    return str(here.parents[1])


def _digest16(*parts: str) -> str:
    blob = "|".join(parts).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _atomic_replace(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(src, dest)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        _atomic_replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Audio primitives (pure-ish; no network)
# ---------------------------------------------------------------------------


def _mono_f32(data: np.ndarray) -> AudioBuffer:
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    return np.ascontiguousarray(data, dtype=np.float32)


def _ensure_rate(audio: np.ndarray, sr_in: int, sr_out: int) -> AudioBuffer:
    audio = _mono_f32(audio)
    if int(sr_in) != int(sr_out):
        audio = np.ascontiguousarray(
            cpp.polyphase_resample(audio, int(sr_in), int(sr_out), 16),
            dtype=np.float32,
        )
    return audio


def _sanitize_audio(audio: np.ndarray) -> AudioBuffer:
    audio = _mono_f32(audio)
    if audio.size == 0:
        return audio
    if not np.isfinite(audio).all():
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(audio, dtype=np.float32)


def _owned(audio: np.ndarray) -> AudioBuffer:
    """Return a contiguous float32 buffer this caller uniquely owns."""
    return np.array(_sanitize_audio(audio), dtype=np.float32, copy=True)


def _is_useful(audio: np.ndarray, sample_rate: int) -> bool:
    return audio.size > int(MIN_USEFUL_SEC * sample_rate)


def _micro_fade(
    audio: np.ndarray,
    sample_rate: int,
    fade_ms: float = MICRO_FADE_MS,
) -> AudioBuffer:
    audio = _owned(audio)
    n = int(round(max(0.0, fade_ms) * 0.001 * sample_rate))
    if n < 2 or audio.size < n * 4:
        return audio
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    audio[:n] *= ramp
    audio[-n:] *= ramp[::-1]
    return audio


def _trim_silence(
    samples: np.ndarray,
    threshold_db: float = SILENCE_THRESHOLD_DB,
    pad_samples: int = 560,
    compact_internal: bool = True,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    """Trim leading/trailing digital silence; collapse internal pauses > 90 ms to ~55 ms."""
    if samples.size == 0:
        return samples
    samples = _sanitize_audio(samples)
    thresh = 10.0 ** (threshold_db / 20.0)
    active = np.where(np.abs(samples) > thresh)[0]
    if active.size == 0:
        return samples
    start = max(0, int(active[0]) - pad_samples)
    end = min(samples.size, int(active[-1]) + pad_samples)
    trimmed = np.ascontiguousarray(samples[start:end], dtype=np.float32)

    if not compact_internal or trimmed.size < int(MIN_COMPACT_AUDIO_SEC * sample_rate):
        return trimmed

    hop = max(1, int(INTERNAL_HOP_SEC * sample_rate))
    n_frames = trimmed.size // hop
    if n_frames < 10:
        return trimmed
    frames = trimmed[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    is_silent = rms < (thresh * 1.35)
    max_keep = max(1, int(round(COMPACT_KEEP_SEC / INTERNAL_HOP_SEC)))
    collapse_after = max(max_keep + 1, int(round(COMPACT_AFTER_SEC / INTERNAL_HOP_SEC)))
    return _compact_silence_runs(
        trimmed,
        hop=hop,
        silent_mask=is_silent,
        max_keep_frames=max_keep,
        collapse_after_frames=collapse_after,
    )


def _compact_silence_runs(
    trimmed: np.ndarray,
    *,
    hop: int,
    silent_mask: np.ndarray,
    max_keep_frames: int,
    collapse_after_frames: int,
) -> AudioBuffer:
    n_frames = int(silent_mask.size)
    keep: list[np.ndarray] = []
    i = 0
    while i < n_frames:
        is_sil = bool(silent_mask[i])
        j = i + 1
        while j < n_frames and bool(silent_mask[j]) == is_sil:
            j += 1
        run = j - i
        if is_sil and run > collapse_after_frames:
            keep_n = min(max_keep_frames, run)
            keep.append(trimmed[i * hop : (i + keep_n) * hop])
        else:
            keep.append(trimmed[i * hop : j * hop])
        i = j
    rem = trimmed[n_frames * hop :]
    if rem.size:
        keep.append(rem)
    if not keep:
        return trimmed
    return np.ascontiguousarray(np.concatenate(keep), dtype=np.float32)


def _match_loudness(
    audio: np.ndarray,
    target_rms_db: float,
    ceiling: float = LOUDNESS_CEILING,
) -> AudioBuffer:
    audio = _owned(audio)
    if audio.size == 0:
        return audio
    rms = float(np.sqrt(np.mean(audio * audio) + 1e-12))
    current_db = 20.0 * math.log10(rms + 1e-12)
    gain = 10.0 ** ((float(target_rms_db) - current_db) / 20.0)
    gain = float(np.clip(gain, 0.15, 6.0))
    out = audio * np.float32(gain)
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > ceiling:
        out *= np.float32(ceiling / peak)
    return np.ascontiguousarray(out, dtype=np.float32)


def analyze_synth_quality(
    audio: np.ndarray,
    sample_rate: int,
    window_sec: float,
    *,
    silence_db: float = -46.0,
) -> QualityScore:
    """Cheap lip-window tightness / energy scorecard for a synthesized clip."""
    audio = _sanitize_audio(audio)
    sr = max(1, int(sample_rate))
    dur = float(audio.size) / float(sr)
    win = max(1e-3, float(window_sec))
    ratio = dur / win
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    rms = float(np.sqrt(np.mean(audio * audio) + 1e-12)) if audio.size else 0.0
    rms_db = 20.0 * math.log10(rms + 1e-12)
    thresh = 10.0 ** (silence_db / 20.0)
    silence_ratio = float(np.mean(np.abs(audio) < thresh)) if audio.size else 1.0
    tightness = float(max(0.0, 1.0 - abs(ratio - 1.0) / 0.28))
    return QualityScore(
        duration_ratio=float(ratio),
        silence_ratio=silence_ratio,
        peak=peak,
        rms_db=rms_db,
        tightness=tightness,
    )


def describe_clip(audio: np.ndarray, sample_rate: int, window_sec: float) -> str:
    q = analyze_synth_quality(audio, sample_rate, window_sec)
    dur = float(audio.size) / float(max(1, sample_rate))
    return (
        f"{dur:.2f}s/{window_sec:.2f}s ratio={q.duration_ratio:.2f} "
        f"peak={q.peak:.3f} rms={q.rms_db:.1f}dB silence={q.silence_ratio:.0%} "
        f"tight={q.tightness:.2f} grade={q.grade}"
    )


def _fit_to_window(
    audio: AudioBuffer,
    window_sec: float,
    sample_rate: int,
) -> tuple[AudioBuffer, bool]:
    """WSOLA toward the lip window; returns (audio, used_l2)."""
    if not _is_useful(audio, sample_rate):
        return audio, False
    clip_dur = float(audio.size) / float(sample_rate)
    win = max(MIN_WINDOW_SEC, float(window_sec))
    try:
        if clip_dur > win * FIT_LONG_TRIGGER:
            scale = float(
                np.clip((win * FIT_LONG_TARGET) / clip_dur, *FIT_LONG_SCALE)
            )
            stretched = cpp.wsola_stretch(audio, scale, sample_rate, 0)
            stretched = _sanitize_audio(stretched)
            if _is_useful(stretched, sample_rate):
                return stretched, True
        elif clip_dur < win * FIT_SHORT_TRIGGER:
            scale = float(
                np.clip((win * FIT_SHORT_TARGET) / clip_dur, *FIT_SHORT_SCALE)
            )
            stretched = cpp.wsola_stretch(audio, scale, sample_rate, 0)
            stretched = _sanitize_audio(stretched)
            if _is_useful(stretched, sample_rate):
                return stretched, True
    except Exception:
        _LOG.debug("WSOLA window-fit failed", exc_info=True)
    return audio, False


# ---------------------------------------------------------------------------
# Pitch / contour lock
# ---------------------------------------------------------------------------


def _load_or_extract_utterance_video_pitch(
    project: DubProject,
    work_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Load pre-processed video utterance pitch/behavior profiles from voice_identity_memory.json."""
    mem_path = work_dir.parent / "voices" / "voice_identity_memory.json"
    if mem_path.exists():
        try:
            with open(mem_path, encoding="utf-8") as f:
                data = json.load(f)
            utterances = data.get("utterances") if isinstance(data, dict) else None
            if isinstance(utterances, dict) and utterances:
                return {
                    str(k): v for k, v in utterances.items() if isinstance(v, dict)
                }
        except Exception:
            _LOG.warning("Failed reading %s; will extract F0 from audio", mem_path)

    out: dict[str, dict[str, Any]] = {}
    norm_wav = work_dir / "source_norm_48k.wav"
    if norm_wav.exists():
        try:
            wav, sr = sf.read(str(norm_wav), dtype="float32")
            wav = _mono_f32(wav)
            sr_i = int(sr)
            for u in project.utterances:
                try:
                    s0 = max(0, int(round(u.start_sec * sr_i)))
                    s1 = min(len(wav), int(round(u.end_sec * sr_i)))
                    measured = measure_true_f0_contour(
                        wav[s0:s1], speaker_id=u.speaker_id, sample_rate=sr_i
                    )
                    out[u.utt_id] = PitchProfile.from_mapping(
                        measured if isinstance(measured, Mapping) else None,
                        fallback=PitchProfile.from_speaker(u.speaker_id),
                    ).to_dict()
                except Exception:
                    out[u.utt_id] = PitchProfile.from_speaker(u.speaker_id).to_dict()
            if out:
                return out
        except Exception:
            _LOG.warning("F0 extract from %s failed", norm_wav, exc_info=True)

    for u in project.utterances:
        out[u.utt_id] = PitchProfile.from_speaker(u.speaker_id).to_dict()
    return out


def _profile_for(
    pitch_map: Mapping[str, Mapping[str, Any]],
    utt_id: str,
    speaker_id: str,
) -> PitchProfile:
    return PitchProfile.from_mapping(
        pitch_map.get(utt_id),
        fallback=PitchProfile.from_speaker(speaker_id),
    )


def _clamp_register_to_baseline(register_hz: float, baseline_hz: float, max_semitones: float) -> float:
    """Bound how far the engine may move a clip away from the synthesizer's own pitch.

    A clone already carries the person's identity, so large global shifts mostly add artifacts and
    make a character land in the wrong register. The speaker's measured register is kept as the
    target but limited to ``max_semitones`` from the synth baseline.
    """
    if register_hz <= MIN_VALID_F0_HZ or baseline_hz <= MIN_VALID_F0_HZ or max_semitones <= 0.0:
        return register_hz
    cents = 1200.0 * math.log2(register_hz / baseline_hz)
    limit = 100.0 * float(max_semitones)
    if abs(cents) <= limit:
        return register_hz
    return float(baseline_hz * (2.0 ** (np.sign(cents) * limit / 1200.0)))


def _speaker_register_profile(
    pitch_map: Mapping[str, Mapping[str, Any]],
    speaker_id: str,
    register_hz: float,
    baseline_hz: float = DEFAULT_F0_HZ,
    max_semitones: float = 3.0,
) -> PitchProfile:
    """One flat pitch target per speaker, held constant across every line they speak.

    Used when a real timbre clone carries the voice: per-utterance onset/coda targets make
    the same character land on a different register every line, and the half-clip contour
    splice adds an audible pitch step mid-sentence. Sentence-level intonation is left to the
    synthesizer, which produces natural contours instead.
    """
    flat = float(register_hz)
    if flat <= MIN_VALID_F0_HZ:
        flat = _speaker_f0_default(speaker_id)
    flat = _clamp_register_to_baseline(flat, baseline_hz, max_semitones)
    # Keep the clip's own loudness behaviour, but flatten the pitch targets to the speaker's.
    ref = PitchProfile.from_mapping(
        next((v for v in pitch_map.values() if v), None),
        fallback=PitchProfile.from_speaker(speaker_id),
    )
    return replace(ref, f0_med=flat, f0_start=flat, f0_end=flat, f0_slope=0.0)


def _ratio_pitch_shift(
    audio: AudioBuffer,
    ratio: float,
    sample_rate: int,
) -> AudioBuffer:
    """Cheap pitch shift: resample then WSOLA-restore original duration."""
    ratio = float(np.clip(ratio, *PITCH_SHIFT_RATIO_RANGE))
    if abs(ratio - 1.0) < 0.03 or audio.size == 0:
        return audio
    target_len = int(audio.size)
    virt_sr = max(8_000, int(round(sample_rate / ratio)))
    resampled = _ensure_rate(audio, sample_rate, virt_sr)
    if resampled.size < 16:
        return audio
    scale = float(target_len) / float(resampled.size)
    try:
        restored = cpp.wsola_stretch(resampled, scale, sample_rate, 0)
    except Exception:
        return audio
    restored = _sanitize_audio(restored)
    return restored if _is_useful(restored, sample_rate) else audio


def _lock_pitch_to_video(
    audio: np.ndarray,
    profile: PitchProfile,
    speaker_id: str,
    sample_rate: int,
) -> AudioBuffer:
    audio = _sanitize_audio(audio)
    if not _is_useful(audio, sample_rate):
        return audio

    try:
        locked = _call_flexible(
            lock_utterance_pitch_and_contour_to_video,
            audio,
            speaker_id=speaker_id,
            sample_rate=sample_rate,
            f0_med=profile.f0_med,
            f0_start=profile.f0_start,
            f0_end=profile.f0_end,
            f0_slope=profile.f0_slope,
            f0_std=profile.f0_std,
            rms_db=profile.rms_db,
            video_profile=profile.to_dict(),
        )
        arr: np.ndarray | None = None
        if isinstance(locked, np.ndarray):
            arr = locked
        elif isinstance(locked, tuple) and locked and isinstance(locked[0], np.ndarray):
            arr = locked[0]
        if arr is not None:
            arr = _sanitize_audio(arr)
            if _is_useful(arr, sample_rate):
                return arr
    except TypeError:
        _LOG.debug("contour-lock signature mismatch; using ratio shift")
    except Exception:
        _LOG.debug("contour-lock backend failed; using ratio shift", exc_info=True)

    try:
        measured = measure_true_f0_contour(
            audio, speaker_id=speaker_id, sample_rate=sample_rate
        )
        src_med = float((measured or {}).get("f0_med") or 0.0)
    except Exception:
        src_med = 0.0
    if src_med > MIN_VALID_F0_HZ and profile.f0_med > MIN_VALID_F0_HZ:
        return _ratio_pitch_shift(audio, profile.f0_med / src_med, sample_rate)
    return audio


def _shift_to_register(
    audio: np.ndarray,
    target_hz: float,
    speaker_id: str,
    sample_rate: int,
) -> AudioBuffer:
    """Move a clip to a constant register with ONE global shift, then close the loop once.

    Used instead of the per-utterance contour lock when cloning is active: the half-clip splice
    there shifts the two halves of a sentence by different amounts, which is heard as the voice
    changing mid-line. Natural intonation is left to the synthesizer.
    """
    audio = _sanitize_audio(audio)
    if not _is_useful(audio, sample_rate) or target_hz <= MIN_VALID_F0_HZ:
        return audio
    try:
        measured = measure_true_f0_contour(audio, speaker_id=speaker_id, sample_rate=sample_rate)
        src_med = float((measured or {}).get("f0_med") or 0.0)
    except Exception:
        src_med = 0.0
    if src_med <= MIN_VALID_F0_HZ:
        return audio
    y = _ratio_pitch_shift(audio, target_hz / src_med, sample_rate)
    try:  # single verification pass, only if we really are off-register
        re_med = float((measure_true_f0_contour(y, speaker_id=speaker_id, sample_rate=sample_rate) or {}).get("f0_med") or 0.0)
        if re_med > MIN_VALID_F0_HZ and abs(target_hz - re_med) / target_hz > 0.06:
            y = _ratio_pitch_shift(y, target_hz / re_med, sample_rate)
    except Exception:
        _LOG.debug("register verification pass skipped", exc_info=True)
    return y


def _compute_speaker_const_ratios(
    synth_buffers: Mapping[LangUttKey, np.ndarray],
    utt_map: Mapping[str, Any],
    spk_map: Mapping[str, Any],
    sample_rate: int,
    max_semitones: float,
) -> dict[str, float]:
    """One pitch ratio per speaker, from a pooled (long, reliable) measurement.

    Chasing each short clip's own F0 turns detector noise into line-to-line pitch variation. The
    carrier register is instead measured once over all of a speaker's clips, so every line gets the
    same constant transposition and only the synthesizer's own natural intonation varies.
    """
    pooled: dict[str, list[np.ndarray]] = {}
    for (lang, uid), clip in synth_buffers.items():
        utt = utt_map.get(uid)
        sid = getattr(utt, "speaker_id", "") if utt is not None else ""
        if sid and clip is not None and clip.size >= int(0.30 * sample_rate):
            pooled.setdefault(sid, []).append(clip)

    ratios: dict[str, float] = {}
    for sid, clips in pooled.items():
        spk = spk_map.get(sid)
        register_hz = _resolve_pitch_hz(spk, sid, DEFAULT_F0_HZ)
        target = _clamp_register_to_baseline(register_hz, MISSING_SPEAKER_F0_HZ, max_semitones)
        # Robust carrier register: median of each clip's own F0 (avoids the concatenation
        # artifact of measuring one long blob, and is a stable aggregate, not a per-clip chase).
        per_clip_med: list[float] = []
        for clip in clips[:48]:
            if clip.size < int(0.35 * sample_rate):
                continue
            try:
                m = float((measure_true_f0_contour(clip, speaker_id=sid, sample_rate=sample_rate) or {}).get("f0_med") or 0.0)
            except Exception:
                m = 0.0
            if m > MIN_VALID_F0_HZ:
                per_clip_med.append(m)
        if not per_clip_med:
            continue
        carrier = float(np.median(per_clip_med))
        if carrier <= MIN_VALID_F0_HZ or target <= MIN_VALID_F0_HZ:
            continue
        # Bound the transposition itself: register estimates on short synth clips can be off by
        # several semitones, and a large shift is exactly what makes a character sound wrong.
        limit = 2.0 ** (float(max_semitones) / 12.0) if max_semitones > 0 else 1.0
        ratio = float(np.clip(target / carrier, 1.0 / limit, limit))
        ratio = float(np.clip(ratio, *PITCH_SHIFT_RATIO_RANGE))
        if abs(ratio - 1.0) < 0.03:
            ratio = 1.0
        ratios[sid] = ratio
    return ratios


def _condition_to_video(
    audio: np.ndarray,
    profile: PitchProfile,
    speaker_id: str,
    settings: TtsSettings,
    telemetry: TtsTelemetry | None = None,
    const_ratio: float | None = None,
) -> AudioBuffer:
    out = _sanitize_audio(audio)
    if settings.apply_contour_lock:
        if const_ratio is not None:
            # Constant per-speaker transposition: no per-clip F0 chasing.
            locked = _ratio_pitch_shift(out, const_ratio, settings.sample_rate)
        elif settings.speaker_pitch_lock:
            locked = _shift_to_register(out, profile.f0_med, speaker_id, settings.sample_rate)
        else:
            locked = _lock_pitch_to_video(out, profile, speaker_id, settings.sample_rate)
        if _is_useful(locked, settings.sample_rate):
            out = locked
            if telemetry is not None:
                telemetry.contour_locked += 1
    if settings.match_video_loudness:
        matched = _match_loudness(out, profile.rms_db)
        if _is_useful(matched, settings.sample_rate):
            out = matched
            if telemetry is not None:
                telemetry.loudness_matched += 1
    return _micro_fade(out, settings.sample_rate, settings.micro_fade_ms)


# ---------------------------------------------------------------------------
# Voice selection + synthesizer backends
# ---------------------------------------------------------------------------


def _select_neural_voice_and_params(
    lang: str,
    speaker_id: str,
    speaker_pitch_hz: float,
    text_tgt: str,
    target_window_sec: float,
    config: AutoDubConfig | None = None,
    mood: DubMood | str = DubMood.NATURAL,
) -> tuple[str, str, str, bool]:
    """Select native phoneme generator and window-calibrated speaking rate."""
    l_code = normalize_lang_code(lang)
    f0 = speaker_pitch_hz if speaker_pitch_hz > MIN_VALID_F0_HZ else MISSING_SPEAKER_F0_HZ
    extra = _optional_voice_map(_tts_get(config, "neural_voice_map", None))
    male_v, female_v = _voice_pair(l_code, extra)
    voice = female_v if f0 > FEMALE_F0_CUTOFF_HZ else male_v

    ph_count = _phoneme_count(text_tgt, l_code)
    est_base_dur = max(0.45, float(ph_count) / PHONEMES_PER_SEC)
    ratio = est_base_dur / max(0.35, target_window_sec)
    if ratio > 1.16:
        rate_pct = 12
    elif ratio > 1.04:
        rate_pct = 8
    else:
        rate_pct = 4
    rate_pct = int(np.clip(rate_pct + DubMood.parse(mood).rate_bias, 2, 16))
    used_l2 = rate_pct >= 8
    return voice, f"{rate_pct:+d}%", "+0Hz", used_l2


def _espeak_synth(
    text: str,
    voice: str,
    wpm: int,
    espeak_pitch: int,
    sample_rate: int,
) -> AudioBuffer | None:
    espeak_bin = shutil.which("espeak-ng") or shutil.which("espeak")
    if not espeak_bin:
        return None
    try:
        proc = subprocess.run(
            [
                espeak_bin,
                "-v",
                voice,
                "-s",
                str(int(wpm)),
                "-p",
                str(int(espeak_pitch)),
                "--stdout",
                text or " ",
            ],
            capture_output=True,
            check=False,
            timeout=ESPEAK_TIMEOUT_SEC,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        _LOG.debug("espeak failed: %s", exc)
        return None
    if proc.returncode != 0 or len(proc.stdout) <= 64:
        return None
    try:
        import io

        data, sr_in = sf.read(io.BytesIO(proc.stdout), dtype="float32")
    except Exception:
        return None
    arr = _ensure_rate(data, int(sr_in), sample_rate)
    arr = _trim_silence(arr, threshold_db=-45.0, pad_samples=int(0.012 * sample_rate))
    return arr if _is_useful(arr, sample_rate) else None


def _harmonic_placeholder(
    target_window_sec: float,
    speaker_pitch_hz: float,
    sample_rate: int,
    wpm: int,
    base_wpm: int,
) -> AudioBuffer:
    dur = max(0.25, target_window_sec * (float(base_wpm) / float(max(80, wpm))))
    n = int(round(dur * sample_rate))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    sig = np.zeros(n, dtype=np.float32)
    f0 = float(max(MIN_VALID_F0_HZ, speaker_pitch_hz))
    for h in range(1, 6):
        sig += (1.0 / (h**1.15)) * np.sin(2.0 * np.pi * f0 * h * t)
    fade = min(n // 8, int(0.008 * sample_rate))
    if fade >= 2:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        sig[:fade] *= ramp
        sig[-fade:] *= ramp[::-1]
    return np.ascontiguousarray(sig * np.float32(0.22), dtype=np.float32)


def synthesize_segment_with_l2(
    text_tgt: str,
    target_lang: str,
    target_window_sec: float,
    speaker_pitch_hz: float = DEFAULT_F0_HZ,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    min_scale: float = L2_MIN_SCALE,
    max_scale: float = L2_MAX_SCALE,
) -> tuple[np.ndarray, bool]:
    """Synthesize a single segment with L2 phoneme/WPM duration control via espeak-ng."""
    lang = normalize_lang_code(target_lang)
    text = _tts_text(text_tgt, fallback="")
    if not text:
        # No words: return an honest silence of the requested window, not a
        # placeholder voice pretending to speak.
        return np.zeros(int(max(0.05, target_window_sec) * sample_rate), dtype=np.float32), False
    try:
        voice = str(get_lang_metadata(lang).get("espeak_voice", "en-us"))
    except Exception:
        voice = "en-us"
    espeak_pitch = int(np.clip(round((speaker_pitch_hz - 75.0) / 2.2), ESPEAK_PITCH_LO, ESPEAK_PITCH_HI))
    base_wpm = _base_wpm(lang, None)

    def _synth_at_wpm(wpm: int) -> np.ndarray:
        spoken = _espeak_synth(text, voice, wpm, espeak_pitch, sample_rate)
        if spoken is not None:
            return spoken
        return _harmonic_placeholder(target_window_sec, speaker_pitch_hz, sample_rate, wpm, base_wpm)

    base_audio = _synth_at_wpm(base_wpm)
    base_dur = float(base_audio.size) / float(sample_rate)
    win = max(MIN_WINDOW_SEC, target_window_sec)
    ratio = base_dur / win

    if 0.92 <= ratio <= 1.08:
        return base_audio, False

    scale = float(np.clip(ratio, min_scale, max_scale))
    adj_wpm = int(np.clip(round(base_wpm * scale), ESPEAK_WPM_LO, ESPEAK_WPM_HI))
    if abs(adj_wpm - base_wpm) < 8:
        return base_audio, False

    return _synth_at_wpm(adj_wpm), True


# ---------------------------------------------------------------------------
# Decode / RVC
# ---------------------------------------------------------------------------


def _decode_raw_mp3(mp3_path: Path, raw_wav_path: Path, sample_rate: int) -> np.ndarray:
    """Decode MP3 to 48 kHz mono float32 PCM."""
    if not raw_wav_path.exists() or raw_wav_path.stat().st_size < CACHE_WAV_MIN_BYTES:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            try:
                subprocess.run(
                    [
                        ffmpeg, "-y", "-nostdin", "-loglevel", "error",
                        "-i", str(mp3_path),
                        "-ar", str(sample_rate), "-ac", "1",
                        str(raw_wav_path),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                    timeout=FFMPEG_TIMEOUT_SEC,
                )
            except (subprocess.TimeoutExpired, OSError):
                _LOG.debug("ffmpeg decode timed out for %s", mp3_path)
    if raw_wav_path.exists() and raw_wav_path.stat().st_size > CACHE_WAV_MIN_BYTES:
        data, sr_in = sf.read(str(raw_wav_path), dtype="float32")
        return _ensure_rate(data, int(sr_in), sample_rate)
    samples, sr_in = cpp.read_audio_wav(str(mp3_path))
    return _ensure_rate(samples, int(sr_in), sample_rate)


def _rvc_character_assets_available() -> bool:
    """True only if torch is importable AND the opt-in RVC character models are present on disk."""
    try:
        import torch  # noqa: F401
    except Exception:
        return False
    try:
        from autodub.rvc.convert import CHARACTER_RVC, RVC_DIR

        return all((RVC_DIR / spec["pth"]).exists() for spec in CHARACTER_RVC.values())
    except Exception:
        return False


def _release_resident_models() -> None:
    try:
        from autodub.stages import asr as _asr

        _asr._WHISPER_MODELS.clear()
    except Exception:
        pass
    import gc

    gc.collect()


def _run_rvc_jobs(
    jobs: list[dict[str, Any]],
    rvc_dir: Path,
    *,
    batch_size: int,
    timeout_sec: float,
) -> None:
    if not jobs:
        return
    _release_resident_models()
    env = dict(os.environ)
    env["PYTHONPATH"] = _autodub_pythonpath() + os.pathsep + env.get("PYTHONPATH", "")
    env["MALLOC_ARENA_MAX"] = "2"
    jobs.sort(key=lambda j: str(j.get("spk", "")))
    last_err = ""
    for b in range(0, len(jobs), batch_size):
        batch = [j for j in jobs[b : b + batch_size] if not Path(j["out"]).exists()]
        if not batch:
            continue
        job_p = rvc_dir / f"job_{b // batch_size:03d}.json"
        job_p.write_text(json.dumps(batch), encoding="utf-8")
        for _attempt in range(RVC_ATTEMPTS):
            try:
                r = subprocess.run(
                    [sys.executable, "-m", "autodub.rvc.worker", str(job_p)],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                )
                last_err = r.stderr or ""
            except subprocess.TimeoutExpired as exc:
                last_err = f"timeout: {exc}"
            batch = [j for j in batch if not Path(j["out"]).exists()]
            if not batch:
                break
            job_p.write_text(json.dumps(batch), encoding="utf-8")
        if batch:
            raise RuntimeError("character voice conversion failed: " + last_err[-600:])


# ---------------------------------------------------------------------------
# Neural prefetch pipeline
# ---------------------------------------------------------------------------


def _plan_neural_tasks(
    project: DubProject,
    cache_dir: Path,
    *,
    config: AutoDubConfig | None,
    mood: DubMood,
) -> list[_NeuralTask]:
    spk_map = {s.speaker_id: s for s in project.speakers}
    utt_map = {u.utt_id: u for u in project.utterances}
    tasks: list[_NeuralTask] = []
    for track in project.tracks:
        lang = track.target_lang
        for seg in track.segments:
            utt = utt_map.get(seg.utt_id)
            win_sec = _utterance_window_sec(utt, seg, floor=NEURAL_MIN_WINDOW_SEC)
            spk_id = utt.speaker_id if utt else "spk_00"
            spk = spk_map.get(spk_id)
            pitch_hz = _resolve_pitch_hz(spk, spk_id, MISSING_SPEAKER_F0_HZ)
            txt = _tts_text(seg.text_tgt or (utt.text_src if utt else ""))
            if not txt:
                continue
            voice, rate_s, pitch_s, used_l2 = _select_neural_voice_and_params(
                lang, spk_id, pitch_hz, txt, win_sec, config=config, mood=mood
            )
            mp3_digest = _digest16(
                STAGE_ALGO_VERSION, lang, voice, rate_s, pitch_s, txt
            )
            tasks.append(
                _NeuralTask(
                    lang=lang,
                    utt_id=seg.utt_id,
                    speaker_id=spk_id,
                    text=txt,
                    voice=voice,
                    rate=rate_s,
                    pitch=pitch_s,
                    mp3_path=cache_dir / f"ntts_{lang}_{seg.utt_id}_{mp3_digest}.mp3",
                    raw_wav_path=cache_dir / f"ntts_raw_{lang}_{seg.utt_id}_{mp3_digest}.wav",
                    used_l2=used_l2,
                    window_sec=win_sec,
                )
            )
    return tasks


def _run_async(coro: Any) -> None:
    try:
        asyncio.get_running_loop()
        running = True
    except RuntimeError:
        running = False
    if not running:
        asyncio.run(coro)
        return

    box: list[BaseException | None] = [None]

    def _runner() -> None:
        try:
            asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001 — propagate to caller thread
            box[0] = exc

    t = threading.Thread(target=_runner, name="autodub-tts-neural", daemon=True)
    t.start()
    t.join()
    if box[0] is not None:
        raise box[0]


async def _edge_synth_all(
    tasks: Sequence[_NeuralTask],
    *,
    edge_tts: Any,
    concurrency: int,
    timeout_sec: float,
    retries: int,
    circuit: _CircuitBreaker,
    telemetry: TtsTelemetry | None,
) -> None:
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _synth_one(task: _NeuralTask) -> None:
        if task.mp3_path.exists() and task.mp3_path.stat().st_size > CACHE_MP3_MIN_BYTES:
            if telemetry is not None:
                telemetry.cache_hits += 1
            return
        if not circuit.allow():
            return
        async with sem:
            tmp = task.mp3_path.with_suffix(task.mp3_path.suffix + f".{os.getpid()}.part")
            for attempt in range(retries):
                try:
                    comm = edge_tts.Communicate(task.text, task.voice, rate=task.rate, pitch=task.pitch)
                    await asyncio.wait_for(comm.save(str(tmp)), timeout=timeout_sec)
                    if tmp.exists() and tmp.stat().st_size > CACHE_MP3_MIN_BYTES:
                        _atomic_replace(tmp, task.mp3_path)
                        circuit.ok()
                        if telemetry is not None:
                            telemetry.neural_ok += 1
                        return
                except Exception:
                    circuit.fail()
                    if tmp.exists():
                        tmp.unlink(missing_ok=True)
                    await asyncio.sleep(0.2 * (attempt + 1))
            if telemetry is not None:
                telemetry.failures += 1

    await asyncio.gather(*(_synth_one(t) for t in tasks), return_exceptions=True)


def _synthesize_with_carriers(
    project: DubProject,
    work_dir: Path,
    settings: TtsSettings,
    config: AutoDubConfig | None,
    telemetry: TtsTelemetry | None = None,
) -> tuple[dict[tuple[str, str], np.ndarray], dict[tuple[str, str], bool]]:
    """CPU-native carrier synthesis (Pocket/Kokoro/Piper/Melo) with oracle-driven rate.

    Only *neural local* carriers pre-empt the fallback path; the espeak preview
    carrier is left to the existing per-segment fallback so behaviour stays
    identical when no models are installed.
    """
    from autodub.voices.carriers import CarrierBus, CarrierRequest, CarrierUnavailable
    from autodub.voices.duration_oracle import get_oracle

    bus = CarrierBus.from_config(config)
    oracle = get_oracle(work_dir)
    out: dict[tuple[str, str], np.ndarray] = {}
    l2: dict[tuple[str, str], bool] = {}
    spk_map = {s.speaker_id: s for s in project.speakers}
    utt_map = {u.utt_id: u for u in project.utterances}

    for track in project.tracks:
        lang = track.target_lang
        try:
            carrier = bus.carrier_for(lang)
        except CarrierUnavailable:
            continue
        if not carrier.is_neural:
            continue
        est_mb = {"pocket-tts": 180, "kokoro": 140, "piper": 60, "melo-tts": 120}.get(
            carrier.name, 200
        )
        ModelResidencyManager.instance().acquire(carrier.name, estimated_mb=est_mb)
        for seg in track.segments:
            utt = utt_map.get(seg.utt_id)
            win = _utterance_window_sec(utt, seg, floor=MIN_WINDOW_SEC)
            text = _tts_text(seg.text_tgt or (utt.text_src if utt else ""), fallback="")
            if not text:
                continue
            spk = spk_map.get(utt.speaker_id if utt else "")
            pitch = _resolve_pitch_hz(spk, utt.speaker_id if utt else "", DEFAULT_F0_HZ)
            predicted = oracle.predict(carrier.name, lang, text)
            rate = float(np.clip(predicted / max(0.15, win), 0.7, 1.4))
            try:
                res = carrier.synthesize(
                    CarrierRequest(
                        text=text,
                        lang=lang,
                        window_sec=win,
                        rate=rate,
                        pitch_hz=pitch,
                        speaker_id=utt.speaker_id if utt else "",
                    )
                )
            except CarrierUnavailable:
                continue
            audio = _ensure_rate(res.audio, res.sample_rate, settings.sample_rate)
            if not _is_useful(audio, settings.sample_rate):
                continue
            out[(lang, seg.utt_id)] = _owned(audio)
            l2[(lang, seg.utt_id)] = abs(rate - 1.0) > 0.03
            oracle.observe(carrier.name, lang, text, float(audio.size) / settings.sample_rate, rate=rate)
            if telemetry is not None:
                telemetry.neural_ok += 1
                if l2[(lang, seg.utt_id)]:
                    telemetry.l2_applied += 1
    return out, l2


def _prefetch_neural_tts(
    project: DubProject,
    work_dir: Path,
    sample_rate: int,
    config: AutoDubConfig | None = None,
    telemetry: TtsTelemetry | None = None,
) -> tuple[dict[tuple[str, str], np.ndarray], dict[tuple[str, str], bool]]:
    """Synthesize all segments and lock each utterance's pitch (Hz) & contour directly to the original video."""
    try:
        import edge_tts
    except Exception:
        _LOG.warning("edge_tts unavailable; neural carrier skipped")
        return {}, {}

    settings_mood = DubMood.parse(_tts_get(config, "dub_mood", DubMood.NATURAL.value))
    want_rvc = bool(_tts_get(config, "character_rvc", False))
    use_rvc = want_rvc and _rvc_character_assets_available()
    concurrency = int(_cfg_float(config, "neural_concurrency", float(NEURAL_CONCURRENCY), 1, 32))
    timeout_sec = _cfg_float(config, "edge_tts_timeout_sec", EDGE_TTS_TIMEOUT_SEC, 4.0, 60.0)
    retries = int(_cfg_float(config, "edge_tts_retries", float(EDGE_TTS_RETRIES), 1, 5))
    compact = bool(_tts_get(config, "compact_internal_silence", True))
    sil_db = _cfg_float(config, "silence_threshold_db", SILENCE_THRESHOLD_DB, -80.0, -12.0)
    batch_size = int(_cfg_float(config, "rvc_batch_size", float(RVC_BATCH_SIZE), 1, 12))
    rvc_timeout = _cfg_float(config, "rvc_batch_timeout_sec", RVC_BATCH_TIMEOUT_SEC, 30.0, 1800.0)

    cache_dir = work_dir / "neural_tts_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    utt_map = {u.utt_id: u for u in project.utterances}
    video_pitch_map = _load_or_extract_utterance_video_pitch(project, work_dir)
    tasks = _plan_neural_tasks(project, cache_dir, config=config, mood=settings_mood)

    async def _run_all() -> None:
        await _edge_synth_all(
            tasks,
            edge_tts=edge_tts,
            concurrency=concurrency,
            timeout_sec=timeout_sec,
            retries=retries,
            circuit=_CircuitBreaker(),
            telemetry=telemetry,
        )

    try:
        _run_async(_run_all())
    except Exception:
        _LOG.warning("Neural TTS gather failed; falling through to local synth", exc_info=True)

    synth_buffers: dict[LangUttKey, np.ndarray] = {}
    l2_flags: dict[LangUttKey, bool] = {}
    carrier_buffers: dict[LangUttKey, np.ndarray] = {}

    rvc_dir = work_dir / "rvc_cache"
    rvc_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[dict[str, Any]] = []
    meta: dict[LangUttKey, tuple[Path, bool]] = {}
    pad = int(SILENCE_PAD_SEC * sample_rate)

    for task in tasks:
        if not (task.mp3_path.exists() and task.mp3_path.stat().st_size > CACHE_MP3_MIN_BYTES):
            continue
        try:
            raw = _decode_raw_mp3(task.mp3_path, task.raw_wav_path, sample_rate)
            raw = _trim_silence(
                raw,
                threshold_db=sil_db,
                pad_samples=pad,
                compact_internal=compact,
                sample_rate=sample_rate,
            )
            utt = utt_map.get(task.utt_id)
            win_sec = _utterance_window_sec(utt, None, floor=NEURAL_MIN_WINDOW_SEC)
            raw, fitted = _fit_to_window(raw, win_sec, sample_rate)
            used_l2 = task.used_l2 or fitted
            if not _is_useful(raw, sample_rate):
                continue
            profile = _profile_for(video_pitch_map, task.utt_id, task.speaker_id)
            digest = hashlib.sha256(raw.tobytes()[:400_000]).hexdigest()[:12]
            key = f"{task.lang}_{task.utt_id}_{task.speaker_id}_{digest}_{profile.f0_med:.0f}"
            in_p = rvc_dir / f"{key}_carrier.wav"
            out_p = rvc_dir / f"{key}_voice.wav"
            sf.write(str(in_p), raw, sample_rate, subtype="FLOAT")
            meta[(task.lang, task.utt_id)] = (out_p, used_l2)
            carrier_buffers[(task.lang, task.utt_id)] = raw
            if use_rvc and not out_p.exists():
                jobs.append(
                    {
                        "spk": task.speaker_id,
                        "in": str(in_p),
                        "out": str(out_p),
                        "t_start": float(profile.f0_start),
                        "t_end": float(profile.f0_end),
                        "t_med": float(profile.f0_med),
                    }
                )
        except Exception:
            _LOG.debug("carrier decode failed for %s/%s", task.lang, task.utt_id, exc_info=True)
            if telemetry is not None:
                telemetry.failures += 1
            continue

    if jobs:
        _run_rvc_jobs(jobs, rvc_dir, batch_size=batch_size, timeout_sec=rvc_timeout)

    for (lang, uid), (out_p, used_l2) in meta.items():
        use_converted = use_rvc and out_p.exists() and out_p.stat().st_size > RVC_OUT_MIN_BYTES
        if use_converted:
            data, sr_o = sf.read(str(out_p), dtype="float32")
            data = _ensure_rate(data, int(sr_o), sample_rate)
            if telemetry is not None:
                telemetry.rvc_ok += 1
        else:
            data = carrier_buffers.pop((lang, uid), None)
            if data is None:
                continue
            data = _owned(data)
        data = _trim_silence(
            data, threshold_db=-46.0, pad_samples=pad, compact_internal=False, sample_rate=sample_rate
        )
        if _is_useful(data, sample_rate):
            synth_buffers[(lang, uid)] = data
            l2_flags[(lang, uid)] = used_l2
            if used_l2 and telemetry is not None:
                telemetry.l2_applied += 1

    carrier_buffers.clear()
    return synth_buffers, l2_flags


# ---------------------------------------------------------------------------
# Ledger (isolated side effect)
# ---------------------------------------------------------------------------


def _persist_ledger(
    path: Path,
    telemetry: TtsTelemetry,
    rows: list[dict[str, Any]],
) -> None:
    payload = {
        "version": STAGE_ALGO_VERSION,
        "telemetry": telemetry.as_dict(),
        "clips": rows,
    }
    try:
        _atomic_write_text(path, json.dumps(payload, indent=2))
    except Exception:
        _LOG.debug("tts ledger write failed: %s", path, exc_info=True)


# ---------------------------------------------------------------------------
# Stage entry
# ---------------------------------------------------------------------------


def run_tts(
    project: DubProject,
    work_dir: str | Path,
    config: AutoDubConfig,
) -> tuple[DubProject, dict[tuple[str, str], np.ndarray], dict[tuple[str, str], bool]]:
    """Synthesize all target segments across tracks with L2 duration control and video pitch/contour lock."""
    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    settings = TtsSettings.from_sources(project, wdir, config)
    telemetry = TtsTelemetry()
    pitch_map = _load_or_extract_utterance_video_pitch(project, wdir)

    synth_buffers: dict[LangUttKey, np.ndarray] = {}
    l2_flags: dict[LangUttKey, bool] = {}

    # Default path: CPU-native carriers. Cloud/edge voices are preview-only.
    carrier_buffers, carrier_flags = _synthesize_with_carriers(
        project, wdir, settings, config, telemetry=telemetry
    )
    synth_buffers.update(carrier_buffers)
    l2_flags.update(carrier_flags)

    if settings.use_neural:
        neural_buffers, neural_flags = _prefetch_neural_tts(
            project, wdir, settings.sample_rate, config, telemetry=telemetry
        )
        for key, buf in neural_buffers.items():
            synth_buffers.setdefault(key, buf)
            l2_flags.setdefault(key, neural_flags.get(key, False))

    spk_map = {s.speaker_id: s for s in project.speakers}
    utt_map = {u.utt_id: u for u in project.utterances}
    spk_register: dict[str, PitchProfile] = {}
    sr = settings.sample_rate
    score_rows: list[dict[str, Any]] = []

    # Compute one stable pitch ratio per speaker from the raw (un-conditioned) synth pool.
    spk_const_ratio: dict[str, float] = {}
    if settings.speaker_pitch_lock and synth_buffers:
        spk_const_ratio = _compute_speaker_const_ratios(
            synth_buffers, utt_map, spk_map, sr, settings.speaker_pitch_max_semitones
        )

    for track in project.tracks:
        lang = track.target_lang
        for seg in track.segments:
            key: LangUttKey = (lang, seg.utt_id)
            utt = utt_map.get(seg.utt_id)
            win_sec = _utterance_window_sec(utt, seg, floor=MIN_WINDOW_SEC)
            speaker_id = utt.speaker_id if utt else ""
            spk = spk_map.get(speaker_id)
            pitch_hz = _resolve_pitch_hz(spk, speaker_id, DEFAULT_F0_HZ)
            profile = _profile_for(pitch_map, seg.utt_id, speaker_id)
            if settings.speaker_pitch_lock and speaker_id:
                cached = spk_register.get(speaker_id)
                if cached is None:
                    cached = _speaker_register_profile(
                        pitch_map,
                        speaker_id,
                        pitch_hz,
                        MISSING_SPEAKER_F0_HZ,
                        settings.speaker_pitch_max_semitones,
                    )
                    spk_register[speaker_id] = cached
                profile = cached
            source = "neural"

            if key not in synth_buffers:
                clip, used_l2 = synthesize_segment_with_l2(
                    text_tgt=seg.text_tgt,
                    target_lang=lang,
                    target_window_sec=win_sec,
                    speaker_pitch_hz=pitch_hz,
                    sample_rate=sr,
                    min_scale=settings.min_scale,
                    max_scale=settings.max_scale,
                )
                # Heuristic: harmonic placeholder has no espeak bin involvement;
                # espeak path still returns a real speech waveform.
                source = "espeak" if shutil.which("espeak-ng") or shutil.which("espeak") else "harmonic"
                if source == "espeak":
                    telemetry.espeak_ok += 1
                else:
                    telemetry.harmonic_ok += 1
                if used_l2:
                    telemetry.l2_applied += 1
                synth_buffers[key] = clip
                l2_flags[key] = used_l2
            else:
                clip = synth_buffers[key]
                used_l2 = l2_flags.get(key, False)
                source = "neural"

            clip = _condition_to_video(
                clip,
                profile,
                speaker_id,
                settings,
                telemetry,
                const_ratio=spk_const_ratio.get(speaker_id) if settings.speaker_pitch_lock else None,
            )
            synth_buffers[key] = clip
            l2_flags[key] = used_l2

            seg.synth_duration_sec = round(float(clip.size) / float(sr), 4)
            if used_l2 and seg.fit_strategy == FitStrategy.FIT_NONE:
                seg.fit_strategy = FitStrategy.FIT_DURATION

            if settings.write_scorecard:
                q = analyze_synth_quality(clip, sr, win_sec)
                score_rows.append(
                    {
                        "lang": lang,
                        "utt": seg.utt_id,
                        "spk": speaker_id,
                        "src": source,
                        "l2": used_l2,
                        "dur": seg.synth_duration_sec,
                        "win": round(win_sec, 4),
                        "grade": q.grade,
                        "tight": round(q.tightness, 3),
                        "rms_db": round(q.rms_db, 2),
                    }
                )
                _LOG.debug("%s/%s %s %s", lang, seg.utt_id, source, describe_clip(clip, sr, win_sec))

    if settings.write_scorecard:
        _persist_ledger(wdir / "tts_ledger.json", telemetry, score_rows)

    _LOG.info(
        "Stage 8 TTS complete: clips=%d neural=%d cache=%d espeak=%d harmonic=%d "
        "rvc=%d l2=%d contour=%d loud=%d fail=%d (%.2fs)",
        len(synth_buffers),
        telemetry.neural_ok,
        telemetry.cache_hits,
        telemetry.espeak_ok,
        telemetry.harmonic_ok,
        telemetry.rvc_ok,
        telemetry.l2_applied,
        telemetry.contour_locked,
        telemetry.loudness_matched,
        telemetry.failures,
        time.perf_counter() - telemetry.started_mono,
    )
    return project, synth_buffers, l2_flags