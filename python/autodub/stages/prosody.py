"""Stage 9: Self-Trained Character Voice Models & Video Vocal-Behavior Transfer.

Public API
==========
run_prosody(project, source_samples, synth_buffers, config, work_dir=None)
    -> (project, out_buffers)

    ``out_buffers`` maps ``(target_lang, utt_id)`` to **owned** mono float32
    PCM. Every key present in ``synth_buffers`` is present in the result
    (failed clips pass through a sanitized copy).

transfer_utterance_prosody(synth_clip, src_clip, ...)
    Single-clip F0 + timbre transfer (non-batch / tests / fallback).

Side effects (isolated)
-----------------------
* Optional checkpoints under ``{work_dir.parent}/voices/``
  (``*.npy`` FIR, ``*.json`` sidecar, optional ``*.pt``).
* ``trained_voice_models.json`` and ``{work_dir}/prosody_ledger.json``.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Final, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, fftconvolve, sosfilt, sosfilt_zi

from autodub import cpp
from autodub.core.config import AutoDubConfig
from autodub.core.contracts import DubProject
from autodub.models.loader import ModelResidencyManager
from autodub.voices import openvoice_clone
from autodub.voices.character_trainer import (
    estimate_stationary_noise_floor,
    extract_erb_frame_matrix,
    get_speaker_profile,
    train_character_voice_model,
)
from autodub.voices.reference import find_reference_clips

try:
    from scipy.signal import oaconvolve as _oa_convolve
except ImportError:  # pragma: no cover - scipy < 1.4
    _oa_convolve = None

__all__ = [
    "STAGE_ALGO_VERSION",
    "ProsodyScore",
    "ProsodySettings",
    "ProsodyTelemetry",
    "analyze_prosody_match",
    "run_prosody",
    "transfer_utterance_prosody",
]

_LOG = logging.getLogger(__name__)

AudioBuffer: TypeAlias = NDArray[np.float32]
LangUttKey: TypeAlias = tuple[str, str]

# ---------------------------------------------------------------------------
# Hardcoded defaults (soft-overridable via AutoDubConfig section "prosody")
# ---------------------------------------------------------------------------

STAGE_ALGO_VERSION: Final[str] = "9.1.0"

DEFAULT_SAMPLE_RATE: Final[int] = 48_000
MIN_CLIP_SAMPLES: Final[int] = 256
MIN_F0_AUDIO_SEC: Final[float] = 0.05
MIN_PROSODY_AUDIO_SEC: Final[float] = 0.06
MIN_SLICE_SEC: Final[float] = 0.15
MIN_ERB_SAMPLES: Final[int] = 2048

F0_FRAME_MS: Final[float] = 10.0
F0_VOICED_HZ: Final[float] = 70.0
F0_MIN_HZ: Final[float] = 72.0
F0_MAX_HZ: Final[float] = 340.0
F0_FALLBACK_MIN_HZ: Final[float] = 75.0
F0_FALLBACK_MAX_HZ: Final[float] = 360.0
MIN_VALID_SPEAKER_F0: Final[float] = 50.0
DEFAULT_SPEAKER_F0: Final[float] = 135.0

FIR_N_FFT: Final[int] = 2048
FIR_N_TAPS: Final[int] = 513
FIR_N_ERB: Final[int] = 40
FIR_MAX_DB_NEURAL: Final[float] = 16.0
FIR_MAX_DB_RVC: Final[float] = 12.0
FIR_MAX_DB_UTT: Final[float] = 14.0
FIR_SKIP_ABS: Final[float] = 0.02

TRAIN_EPOCHS: Final[int] = 160
TRAIN_EPOCHS_UTT: Final[int] = 60
TRAIN_LR: Final[float] = 0.018
MAX_TRAIN_AUDIO_SEC: Final[float] = 24.0

ROOM_IR_SEC: Final[float] = 0.055
ROOM_WET: Final[float] = 0.055
SYLLABIC_STRENGTH: Final[float] = 0.35
SYLLABIC_MIN_SEC: Final[float] = 0.15
UTT_DYN_SCALE: Final[float] = 0.65
UTT_DYN_CLIP_DB: Final[float] = 4.2
LOUDNESS_CLIP_DB: Final[float] = 24.0
PEAK_CEILING: Final[float] = 0.94
MICRO_FADE_MS: Final[float] = 2.0
DEFAULT_SCENE_RMS_DB: Final[float] = -22.0
DEFAULT_ISOLATION_THR_DB: Final[float] = -40.0
ERB_SYN_THR_DB: Final[float] = -40.0
PITCH_RATIO_RANGE: tuple[float, float] = (0.72, 1.35)
PITCH_SHIFT_RATIO_RANGE: tuple[float, float] = (0.72, 1.38)

OV_DEFAULT_BEST_OF: Final[int] = 2
OV_DEFAULT_MIN_SIMILARITY: Final[float] = 0.40
OV_DEFAULT_DISCRIMINATIVE_WEIGHT: Final[float] = 0.25

_TRAIN_LOCK = threading.Lock()
_SENTINEL: Final[object] = object()

# Wood-paneled office early taps (delay_sec, gain) — RT60 ~0.16 s.
_OFFICE_EARLY_TAPS: Final[tuple[tuple[float, float], ...]] = (
    (0.0082, 0.22),
    (0.0138, -0.16),
    (0.0195, 0.12),
    (0.0264, -0.09),
    (0.0340, 0.06),
    (0.0435, -0.04),
)


# ---------------------------------------------------------------------------
# Value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ProsodySettings:
    sample_rate: int
    use_neural: bool
    rvc_shortcut: bool
    apply_glottal: bool
    apply_syllabic: bool
    apply_deess: bool
    apply_room_ir: bool
    apply_contour_f0: bool
    apply_timbre_fir: bool
    match_utterance_loudness: bool
    train_epochs: int
    train_lr: float
    max_erb_db: float
    rvc_max_erb_db: float
    utt_dyn_scale: float
    utt_dyn_clip_db: float
    peak_ceiling: float
    micro_fade_ms: float
    syllabic_strength: float
    max_train_audio_sec: float
    write_checkpoints: bool
    write_torch_ckpt: bool
    write_scorecard: bool
    reuse_checkpoints: bool
    n_fft: int
    n_taps: int
    n_erb: int
    openvoice_clone: bool
    openvoice_tau: float
    openvoice_best_of: int
    openvoice_verify: bool
    openvoice_min_similarity: float
    openvoice_discriminative_weight: float
    openvoice_accent_flavour: float
    openvoice_scene_local_weight: float
    openvoice_clean_path: bool
    openvoice_tau_grid: tuple[float, ...]

    @classmethod
    def from_sources(
        cls,
        project: DubProject,
        config: AutoDubConfig | None,
        work_dir: Path | None,
    ) -> ProsodySettings:
        cues_path = Path(project.media.path).with_suffix(".cues.json")
        neural_default = not cues_path.exists()
        use_neural = bool(_cfg(config, "tts", "use_neural_tts", neural_default))
        want_rvc = bool(_cfg(config, "tts", "character_rvc", False))
        rvc_shortcut = bool(
            _pget(config, "rvc_loudness_only", True)
        ) and use_neural and want_rvc and _character_rvc_active(config)
        return cls(
            sample_rate=int(project.media.sample_rate or DEFAULT_SAMPLE_RATE),
            use_neural=use_neural,
            rvc_shortcut=rvc_shortcut,
            apply_glottal=bool(_pget(config, "apply_glottal", True)),
            apply_syllabic=bool(_pget(config, "apply_syllabic", True)),
            apply_deess=bool(_pget(config, "apply_deess", True)),
            apply_room_ir=bool(_pget(config, "apply_room_ir", True)),
            apply_contour_f0=bool(_pget(config, "transfer_f0", True)),
            apply_timbre_fir=bool(_pget(config, "apply_timbre_fir", True)),
            match_utterance_loudness=bool(_pget(config, "match_utterance_loudness", True)),
            train_epochs=int(_pfloat(config, "train_epochs", float(TRAIN_EPOCHS), 8, 800)),
            train_lr=_pfloat(config, "train_lr", TRAIN_LR, 1e-4, 0.2),
            max_erb_db=_pfloat(config, "max_erb_db", FIR_MAX_DB_NEURAL, 1.0, 24.0),
            rvc_max_erb_db=_pfloat(config, "rvc_max_erb_db", FIR_MAX_DB_RVC, 1.0, 24.0),
            utt_dyn_scale=_pfloat(config, "utt_dyn_scale", UTT_DYN_SCALE, 0.0, 1.5),
            utt_dyn_clip_db=_pfloat(config, "utt_dyn_clip_db", UTT_DYN_CLIP_DB, 0.5, 12.0),
            peak_ceiling=_pfloat(config, "peak_ceiling", PEAK_CEILING, 0.4, 0.999),
            micro_fade_ms=_pfloat(config, "micro_fade_ms", MICRO_FADE_MS, 0.0, 12.0),
            syllabic_strength=_pfloat(config, "syllabic_strength", SYLLABIC_STRENGTH, 0.0, 1.0),
            max_train_audio_sec=_pfloat(
                config, "max_train_audio_sec", MAX_TRAIN_AUDIO_SEC, 4.0, 120.0
            ),
            write_checkpoints=bool(_pget(config, "write_checkpoints", work_dir is not None)),
            write_torch_ckpt=bool(_pget(config, "write_torch_ckpt", True)),
            write_scorecard=bool(_pget(config, "write_scorecard", True)),
            reuse_checkpoints=bool(_pget(config, "reuse_checkpoints", True)),
            openvoice_clone=_pbool(config, "openvoice_clone", True),
            openvoice_tau=_pfloat(config, "openvoice_tau", 0.4, 0.0, 1.0),
            openvoice_best_of=int(
                _pfloat(config, "openvoice_best_of", float(OV_DEFAULT_BEST_OF), 1, 6)
            ),
            openvoice_verify=_pbool(config, "openvoice_verify", True),
            openvoice_min_similarity=_pfloat(
                config, "openvoice_min_similarity", OV_DEFAULT_MIN_SIMILARITY, 0.0, 0.99
            ),
            openvoice_discriminative_weight=_pfloat(
                config,
                "openvoice_discriminative_weight",
                OV_DEFAULT_DISCRIMINATIVE_WEIGHT,
                0.0,
                1.0,
            ),
            openvoice_accent_flavour=_pfloat(
                config, "openvoice_accent_flavour", 0.0, 0.0, 1.0
            ),
            openvoice_scene_local_weight=_pfloat(
                config, "openvoice_scene_local_weight", 0.30, 0.0, 1.0
            ),
            openvoice_clean_path=_pbool(config, "openvoice_clean_path", True),
            openvoice_tau_grid=_parse_tau_grid(_pget(config, "openvoice_tau_grid", ())),
            n_fft=int(_pfloat(config, "n_fft", float(FIR_N_FFT), 512, 8192)),
            n_taps=int(_pfloat(config, "n_taps", float(FIR_N_TAPS), 65, 4097)),
            n_erb=int(_pfloat(config, "n_erb", float(FIR_N_ERB), 8, 128)),
        )


@dataclass(slots=True)
class ProsodyTelemetry:
    f0_transferred: int = 0
    fir_applied: int = 0
    fir_identity: int = 0
    cloned: int = 0
    clone_attempts: int = 0
    clone_failed: int = 0
    clone_rejected: int = 0
    clone_similarity_sum: float = 0.0
    clone_similarity_n: int = 0
    glottal: int = 0
    syllabic: int = 0
    loudness: int = 0
    trained: int = 0
    ckpt_hits: int = 0
    passthrough: int = 0
    failures: int = 0
    started_mono: float = field(default_factory=time.perf_counter)

    def as_dict(self) -> dict[str, Any]:
        clone_sim = (
            round(self.clone_similarity_sum / self.clone_similarity_n, 4)
            if self.clone_similarity_n
            else None
        )
        return {
            "f0_transferred": self.f0_transferred,
            "fir_applied": self.fir_applied,
            "fir_identity": self.fir_identity,
            "cloned": self.cloned,
            "clone_attempts": self.clone_attempts,
            "clone_failed": self.clone_failed,
            "clone_rejected": self.clone_rejected,
            "clone_similarity": clone_sim,
            "glottal": self.glottal,
            "syllabic": self.syllabic,
            "loudness": self.loudness,
            "trained": self.trained,
            "ckpt_hits": self.ckpt_hits,
            "passthrough": self.passthrough,
            "failures": self.failures,
            "elapsed_sec": round(time.perf_counter() - self.started_mono, 3),
            "algo": STAGE_ALGO_VERSION,
        }


@dataclass(frozen=True, slots=True)
class ProsodyScore:
    loudness_err_db: float
    peak: float
    rms_db: float

    @property
    def grade(self) -> str:
        err = abs(self.loudness_err_db)
        if err <= 1.5 and self.peak <= 0.97:
            return "A"
        if err <= 3.5:
            return "B"
        if err <= 6.0:
            return "C"
        return "D"


@dataclass(frozen=True, slots=True)
class _GlottalSpec:
    hp_hz: float
    subharmonic_fry: float
    nasal_presence: float
    raspy_bite: float
    isolation_thr_db: float
    slug: str
    name: str
    f0_default: float

    @classmethod
    def for_speaker(cls, speaker_id: str) -> _GlottalSpec:
        try:
            spec = get_speaker_profile(speaker_id) or {}
        except Exception:
            spec = {}
        if not isinstance(spec, Mapping):
            spec = {}

        def _f(key: str, default: float) -> float:
            try:
                return float(spec.get(key, default))  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return default

        return cls(
            hp_hz=_f("hp_hz", 80.0),
            subharmonic_fry=_f("subharmonic_fry", 0.02),
            nasal_presence=_f("nasal_presence", 0.0),
            raspy_bite=_f("raspy_bite", 0.02),
            isolation_thr_db=_f("isolation_thr_db", DEFAULT_ISOLATION_THR_DB),
            slug=str(spec.get("slug", speaker_id)),
            name=str(spec.get("name", speaker_id)),
            f0_default=_f("f0_default", DEFAULT_SPEAKER_F0),
        )


# ---------------------------------------------------------------------------
# Config / small pure helpers
# ---------------------------------------------------------------------------


def _cfg(config: AutoDubConfig | None, section: str, key: str, default: Any) -> Any:
    if config is None:
        return default
    try:
        return config.get(section, key, default)
    except Exception:
        return default


def _pget(config: AutoDubConfig | None, key: str, default: Any) -> Any:
    if config is None:
        return default
    val = _cfg(config, "prosody", key, _SENTINEL)
    if val is _SENTINEL:
        return default
    return val


def _pfloat(
    config: AutoDubConfig | None,
    key: str,
    default: float,
    lo: float,
    hi: float,
) -> float:
    try:
        val = float(_pget(config, key, default))
    except (TypeError, ValueError):
        val = default
    return float(min(hi, max(lo, val)))


def _pbool(config: AutoDubConfig | None, key: str, default: bool) -> bool:
    val = _pget(config, key, default)
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "on")
    return bool(val)


def _parse_tau_grid(value: Any) -> tuple[float, ...]:
    """Accept ``"0.25,0.4,0.55"`` or a list of floats and return a clamped tuple."""
    if value is None or value == "":
        return ()
    if isinstance(value, str):
        raw = [part for part in value.replace(";", ",").split(",") if part.strip()]
    elif isinstance(value, Sequence):
        raw = list(value)
    else:
        return ()
    out: list[float] = []
    for item in raw:
        try:
            tau = float(item)
        except (TypeError, ValueError):
            continue
        tau = round(float(min(1.0, max(0.0, tau))), 4)
        if tau not in out:
            out.append(tau)
    return tuple(out[:6])


def _call_flexible(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(*args, **kwargs)
    filled = set(list(sig.parameters)[: len(args)])
    accepted = {
        name
        for name, p in sig.parameters.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return fn(*args, **{k: v for k, v in kwargs.items() if k in accepted and k not in filled})


def _character_rvc_active(config: AutoDubConfig | None) -> bool:
    if not bool(_cfg(config, "tts", "character_rvc", False)):
        return False
    try:
        from autodub.stages.tts import _rvc_character_assets_available

        return bool(_rvc_character_assets_available())
    except Exception:
        pass
    try:
        import torch  # noqa: F401
        from autodub.rvc.convert import CHARACTER_RVC, RVC_DIR

        return all((RVC_DIR / spec["pth"]).exists() for spec in CHARACTER_RVC.values())
    except Exception:
        return False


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


def _erb_signature(erb: np.ndarray) -> str:
    raw = np.ascontiguousarray(erb, dtype=np.float32).tobytes()[:80_000]
    return hashlib.sha256(raw).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Audio primitives
# ---------------------------------------------------------------------------


def _mono_f32(data: np.ndarray) -> AudioBuffer:
    arr = np.asarray(data)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _sanitize_audio(audio: np.ndarray) -> AudioBuffer:
    audio = _mono_f32(audio)
    if audio.size == 0:
        return audio
    if not np.isfinite(audio).all():
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(audio, dtype=np.float32)


def _owned(audio: np.ndarray) -> AudioBuffer:
    return np.array(_sanitize_audio(audio), dtype=np.float32, copy=True)


def _is_useful(audio: np.ndarray, min_samples: int = MIN_CLIP_SAMPLES) -> bool:
    return int(getattr(audio, "size", 0)) >= int(min_samples)


def _rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 1e-8
    return float(np.sqrt(np.mean(audio * audio))) + 1e-8


def _rms_db(audio: np.ndarray) -> float:
    return 20.0 * math.log10(_rms(audio))


def _micro_fade(audio: np.ndarray, sample_rate: int, fade_ms: float) -> AudioBuffer:
    audio = _owned(audio)
    n = int(round(max(0.0, fade_ms) * 0.001 * sample_rate))
    if n < 2 or audio.size < n * 4:
        return audio
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    audio[:n] *= ramp
    audio[-n:] *= ramp[::-1]
    return audio


def _limit_peak(audio: np.ndarray, ceiling: float) -> AudioBuffer:
    audio = _sanitize_audio(audio)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > ceiling:
        audio = np.ascontiguousarray(audio * np.float32(ceiling / (peak + 1e-12)), dtype=np.float32)
    return audio


def _match_rms(audio: np.ndarray, target_rms: float) -> AudioBuffer:
    audio = _sanitize_audio(audio)
    scale = float(target_rms) / _rms(audio)
    scale = float(np.clip(scale, 1e-3, 32.0))
    return np.ascontiguousarray(audio * np.float32(scale), dtype=np.float32)


def _convolve_same(signal: np.ndarray, kernel: np.ndarray) -> AudioBuffer:
    signal = _sanitize_audio(signal)
    kernel = _sanitize_audio(kernel)
    if signal.size == 0 or kernel.size == 0:
        return signal
    try:
        if _oa_convolve is not None:
            y = _oa_convolve(signal, kernel, mode="same")
        else:
            y = fftconvolve(signal, kernel, mode="same")
    except Exception:
        y = fftconvolve(signal, kernel, mode="same")
    return _sanitize_audio(y)


def _nyquist_pair(lo_hz: float, hi_hz: float, sample_rate: int) -> tuple[float, float] | None:
    nyq = 0.5 * float(sample_rate)
    if nyq <= 1.0:
        return None
    lo = lo_hz / nyq
    hi = hi_hz / nyq
    if hi <= 0.02 or lo >= 0.98:
        return None
    lo = min(max(lo, 0.01), 0.96)
    hi = min(max(hi, lo + 0.02), 0.99)
    return float(lo), float(hi)


def _sos_highpass(hp_hz: float, sample_rate: int) -> np.ndarray | None:
    nyq = 0.5 * float(sample_rate)
    w = float(hp_hz) / nyq if nyq > 1.0 else 0.0
    if w <= 0.005 or w >= 0.95:
        return None
    try:
        return butter(2, min(w, 0.95), btype="highpass", output="sos")
    except Exception:
        return None


def _sos_band(lo_hz: float, hi_hz: float, sample_rate: int) -> np.ndarray | None:
    pair = _nyquist_pair(lo_hz, hi_hz, sample_rate)
    if pair is None:
        return None
    try:
        return butter(2, pair, btype="bandpass", output="sos")
    except Exception:
        return None


def _filt(sos: np.ndarray | None, x: np.ndarray) -> AudioBuffer:
    x = _sanitize_audio(x)
    if sos is None or x.size == 0:
        return x
    try:
        zi = sosfilt_zi(sos) * float(x[0])
        y, _ = sosfilt(sos, x, zi=zi)
        return _sanitize_audio(y)
    except Exception:
        return x


def _slice_source(
    source: np.ndarray,
    start_sec: float,
    end_sec: float,
    sample_rate: int,
) -> AudioBuffer:
    s0 = max(0, int(round(float(start_sec) * sample_rate)))
    s1 = min(source.size, int(round(float(end_sec) * sample_rate)))
    if s1 <= s0:
        return np.zeros(0, dtype=np.float32)
    return np.ascontiguousarray(source[s0:s1], dtype=np.float32)


def _pool_chunks(
    chunks: Sequence[np.ndarray],
    sample_rate: int,
    max_sec: float,
) -> AudioBuffer:
    usable = [_sanitize_audio(c) for c in chunks if c is not None and c.size > 0]
    if not usable:
        return np.zeros(0, dtype=np.float32)
    budget = max(MIN_ERB_SAMPLES, int(max_sec * sample_rate))
    total = int(sum(c.size for c in usable))
    if total <= budget:
        return np.ascontiguousarray(np.concatenate(usable), dtype=np.float32)
    per = max(MIN_ERB_SAMPLES // max(1, len(usable)), budget // len(usable))
    pieces: list[np.ndarray] = []
    taken = 0
    for c in usable:
        if taken >= budget:
            break
        n = min(int(c.size), per, budget - taken)
        start = max(0, (int(c.size) - n) // 2)
        pieces.append(c[start : start + n])
        taken += n
    if not pieces:
        return usable[0][:budget]
    return np.ascontiguousarray(np.concatenate(pieces), dtype=np.float32)


def _fit_sample_count(audio: AudioBuffer, target_len: int) -> AudioBuffer:
    """Linearly map ``audio`` onto exactly ``target_len`` samples without changing sr.

    ``librosa.resample(orig_sr=sr, target_sr=sr, target_length=...)`` returns the
    input unchanged, so the old length-lock code silently did nothing.  The clone
    output only differs by a few vocoder frames; endpoint-anchored interpolation
    is enough to restore the timeline lock without adding a second resampler.
    """
    audio = _sanitize_audio(audio)
    target_len = int(target_len)
    if audio.size == 0 or target_len <= 0 or audio.size == target_len:
        return audio
    x_old = np.arange(audio.size, dtype=np.float64)
    x_new = np.linspace(0.0, float(audio.size - 1), target_len, dtype=np.float64)
    return np.ascontiguousarray(np.interp(x_new, x_old, audio).astype(np.float32))


def _cheap_pitch_shift(audio: AudioBuffer, ratio: float, sample_rate: int) -> AudioBuffer:
    ratio = float(np.clip(ratio, *PITCH_SHIFT_RATIO_RANGE))
    if abs(ratio - 1.0) < 0.03 or audio.size < 16:
        return audio
    target_len = int(audio.size)
    virt_sr = max(8_000, int(round(sample_rate / ratio)))
    resampled = np.ascontiguousarray(
        cpp.polyphase_resample(_sanitize_audio(audio), int(sample_rate), int(virt_sr), 16),
        dtype=np.float32,
    )
    if resampled.size < 16:
        return audio
    scale = float(target_len) / float(resampled.size)
    try:
        restored = cpp.wsola_stretch(resampled, scale, sample_rate, 0)
    except Exception:
        return audio
    restored = _sanitize_audio(restored)
    return restored if _is_useful(restored) else audio


# ---------------------------------------------------------------------------
# F0
# ---------------------------------------------------------------------------


def _extract_f0_contour(samples: np.ndarray, sample_rate: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
    """Extract frame-level F0 contour using C++ YIN/DIO estimator."""
    samples = _sanitize_audio(samples)
    if samples.size < int(MIN_F0_AUDIO_SEC * sample_rate):
        return np.zeros(1, dtype=np.float32)
    try:
        contour = np.asarray(
            cpp.extract_f0_contour_hz(samples, sample_rate, F0_FRAME_MS),
            dtype=np.float32,
        )
        if contour.size > 0:
            return np.nan_to_num(contour, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        _LOG.debug("C++ F0 extractor unavailable; using autocorrelation fallback")

    frame_len = int(0.025 * sample_rate)
    hop = int(0.010 * sample_rate)
    if frame_len < 8 or hop < 1:
        return np.zeros(1, dtype=np.float32)
    n_frames = max(1, (samples.size - frame_len) // hop + 1)
    f0 = np.zeros(n_frames, dtype=np.float32)
    min_lag = max(1, int(sample_rate / F0_FALLBACK_MAX_HZ))
    max_lag = max(min_lag + 2, int(sample_rate / F0_FALLBACK_MIN_HZ))
    energy_gate = 0.012
    for i in range(n_frames):
        seg = samples[i * hop : i * hop + frame_len]
        if seg.size < frame_len or float(np.sqrt(np.mean(seg * seg))) < energy_gate:
            continue
        seg0 = seg - float(np.mean(seg))
        corr = np.correlate(seg0, seg0, mode="full")[frame_len - 1 :]
        if max_lag >= corr.size or corr[0] <= 1e-12:
            continue
        d = np.diff(corr[: max_lag + 1])
        z = np.where(d > 0)[0]
        s_l = max(min_lag, int(z[0])) if z.size else min_lag
        if s_l >= max_lag:
            continue
        lag = s_l + int(np.argmax(corr[s_l:max_lag]))
        if corr[lag] > 0.45 * corr[0]:
            f0[i] = float(sample_rate) / float(max(lag, 1))
    return f0


def _transfer_f0_register(
    synth: AudioBuffer,
    src: AudioBuffer,
    speaker_target_f0: float,
    sample_rate: int,
    pitch_strength: float = 1.0,
) -> tuple[AudioBuffer, bool]:
    src_f0 = _extract_f0_contour(src, sample_rate)
    syn_f0 = _extract_f0_contour(synth, sample_rate)
    src_voiced = src_f0[src_f0 > F0_VOICED_HZ]
    syn_voiced = syn_f0[syn_f0 > F0_VOICED_HZ]
    if syn_voiced.size < 3:
        return synth, False

    syn_med = float(np.median(syn_voiced))
    syn_std = float(np.std(syn_voiced)) + 1e-5
    if src_voiced.size >= 3:
        src_med = float(np.median(src_voiced))
        src_std = float(np.std(src_voiced))
        target_med = 0.75 * src_med + 0.25 * float(speaker_target_f0)
        target_std = float(np.clip(src_std, 8.0, 42.0))
    else:
        target_med = float(speaker_target_f0)
        target_std = syn_std

    pitch_ratio = float(np.clip(target_med / max(75.0, syn_med), *PITCH_RATIO_RANGE))
    var_scale = float(np.clip(target_std / max(6.0, syn_std), 0.80, 1.25))
    # Emotional intensity scales how much prosody is actually transplanted.
    strength = float(np.clip(pitch_strength, 0.0, 1.0))
    pitch_ratio = 1.0 + (pitch_ratio - 1.0) * strength
    var_scale = 1.0 + (var_scale - 1.0) * strength
    if abs(pitch_ratio - 1.0) <= 0.03 and abs(var_scale - 1.0) <= 0.06:
        return synth, False

    new_f0 = np.zeros_like(syn_f0)
    voiced_mask = syn_f0 > F0_VOICED_HZ
    new_f0[voiced_mask] = np.clip(
        target_med + (syn_f0[voiced_mask] - syn_med) * var_scale,
        F0_MIN_HZ,
        F0_MAX_HZ,
    )
    try:
        out = np.asarray(
            cpp.world_prosody_transfer(synth, syn_f0, new_f0, sample_rate, F0_FRAME_MS),
            dtype=np.float32,
        )
        out = _sanitize_audio(out)
        if _is_useful(out):
            return out, True
    except Exception:
        _LOG.debug("WORLD prosody transfer failed; using ratio pitch shift")
    shifted = _cheap_pitch_shift(synth, pitch_ratio, sample_rate)
    return shifted, _is_useful(shifted)


# ---------------------------------------------------------------------------
# FIR / room / syllabic / glottal
# ---------------------------------------------------------------------------


def _design_minphase_fir_from_erb_delta(
    erb_delta: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    n_fft: int = FIR_N_FFT,
    n_taps: int = FIR_N_TAPS,
    max_db: float = FIR_MAX_DB_NEURAL,
) -> np.ndarray:
    """Design a minimum-phase FIR from the CharacterVoiceModel's ERB delta."""
    delta = np.asarray(erb_delta, dtype=np.float64).reshape(-1)
    if delta.size == 0:
        h = np.zeros(int(n_taps), dtype=np.float32)
        h[0] = 1.0
        return h

    n_fft = int(max(256, n_fft))
    n_taps = int(max(17, n_taps))
    if n_taps % 2 == 0:
        n_taps += 1
    nyq = 0.5 * float(sample_rate)
    hi = max(200.0, min(7600.0, nyq * 0.92))
    lo = min(70.0, hi * 0.15)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(sample_rate))
    centers = np.geomspace(lo, hi, delta.size)
    interp_log = np.interp(
        np.log(np.maximum(freqs, 40.0)),
        np.log(centers),
        delta,
    )

    max_neper = float(max_db) * (math.log(10.0) / 20.0)
    d = np.clip(interp_log, -max_neper, max_neper)
    w_mask = np.ones_like(d)
    lo_cut, hi_cut = 72.0, min(6600.0, nyq * 0.85)
    below = freqs < lo_cut
    w_mask[below] = np.clip((freqs[below] - 38.0) / 34.0, 0.0, 1.0)
    above = freqs > hi_cut
    span = max(400.0, nyq - hi_cut)
    w_mask[above] = np.clip(1.0 - (freqs[above] - hi_cut) / span, 0.0, 1.0)
    d = d * w_mask

    cep = np.fft.irfft(d, n=n_fft)
    cep_min = np.zeros_like(cep)
    cep_min[0] = cep[0]
    cep_min[1 : n_fft // 2] = 2.0 * cep[1 : n_fft // 2]
    if n_fft % 2 == 0:
        cep_min[n_fft // 2] = cep[n_fft // 2]
    h_min = np.exp(np.fft.rfft(cep_min, n=n_fft))
    h = np.real(np.fft.irfft(h_min, n=n_fft))[:n_taps]
    win = np.hanning(n_taps * 2)[n_taps:]
    h = h * win
    en = float(np.sqrt(np.sum(h * h))) + 1e-8
    return (h / en).astype(np.float32)


def _identity_fir(n_taps: int = FIR_N_TAPS) -> AudioBuffer:
    h = np.zeros(int(n_taps), dtype=np.float32)
    h[0] = 1.0
    return h


def _build_room_early_reflections_ir(sample_rate: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
    """Construct a damped wood-paneled office early-reflection IR (RT60 ~0.16s)."""
    ir_len = max(8, int(ROOM_IR_SEC * sample_rate))
    ir = np.zeros(ir_len, dtype=np.float32)
    ir[0] = 1.0
    for delay_s, gain in _OFFICE_EARLY_TAPS:
        idx = int(round(delay_s * sample_rate))
        if 0 < idx < ir_len:
            ir[idx] = np.float32(gain)
    sos_bp = _sos_band(240.0, 4200.0, sample_rate)
    direct = np.zeros(ir_len, dtype=np.float32)
    direct[0] = 1.0
    ir_refl = _filt(sos_bp, ir - direct) if sos_bp is not None else (ir - direct)
    out = np.zeros(ir_len, dtype=np.float32)
    out[0] = 1.0
    out += np.float32(ROOM_WET) * ir_refl
    return np.ascontiguousarray(out, dtype=np.float32)


def _transfer_utterance_syllabic_behavior(
    synth_wav: np.ndarray,
    src_wav: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    strength: float = 0.36,
) -> np.ndarray:
    """Transfer linearly time-warped syllabic stress from the original video utterance."""
    synth_wav = _sanitize_audio(synth_wav)
    src_wav = _sanitize_audio(src_wav)
    min_n = int(SYLLABIC_MIN_SEC * sample_rate)
    if synth_wav.size < min_n or src_wav.size < min_n or strength <= 1e-6:
        return synth_wav
    win = max(1, int(0.045 * sample_rate))
    kern = np.ones(win, dtype=np.float32) / float(win)
    env_src = np.sqrt(np.convolve(src_wav * src_wav, kern, mode="same") + 1e-9)
    env_syn = np.sqrt(np.convolve(synth_wav * synth_wav, kern, mode="same") + 1e-9)

    x_src = np.linspace(0.0, 1.0, env_src.size, dtype=np.float64)
    x_syn = np.linspace(0.0, 1.0, env_syn.size, dtype=np.float64)
    env_src_warped = np.interp(x_syn, x_src, env_src).astype(np.float32)

    src_pos = env_src_warped[env_src_warped > 1e-4]
    syn_pos = env_syn[env_syn > 1e-4]
    med_src = float(np.median(src_pos)) if src_pos.size else 1.0
    med_syn = float(np.median(syn_pos)) if syn_pos.size else 1.0
    rel_src = np.clip(env_src_warped / max(1e-5, med_src), 0.45, 2.10)
    rel_syn = np.clip(env_syn / max(1e-5, med_syn), 0.45, 2.10)

    gain_curve = np.clip((rel_src / rel_syn) ** float(strength), 0.72, 1.42).astype(np.float32)
    gain_curve = np.convolve(gain_curve, kern, mode="same").astype(np.float32)
    return np.ascontiguousarray(synth_wav * gain_curve, dtype=np.float32)


def _apply_pre_model_glottal_and_behavior(
    clip: np.ndarray,
    src_slice: np.ndarray,
    room_ir: np.ndarray,
    speaker_id: str = "spk_00",
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    apply_glottal: bool = True,
    apply_syllabic: bool = True,
    apply_deess: bool = True,
    apply_room_ir: bool = True,
    syllabic_strength: float = SYLLABIC_STRENGTH,
) -> np.ndarray:
    """Glottal texture, syllabic stress, de-essing & room IR prior to the CharacterVoiceModel."""
    clip = _sanitize_audio(clip)
    if clip.size < MIN_CLIP_SAMPLES:
        return clip
    spec = _GlottalSpec.for_speaker(speaker_id)
    in_rms = _rms(clip)
    y = clip

    if apply_glottal:
        y = _filt(_sos_highpass(spec.hp_hz, sample_rate), y)
        if spec.subharmonic_fry > 0.03:
            chest = _filt(_sos_band(82.0, 340.0, sample_rate), y)
            y = (y + np.float32(spec.subharmonic_fry) * np.tanh(chest * 2.4)).astype(np.float32)
        if spec.nasal_presence > 0.03:
            nasal = _filt(_sos_band(1100.0, 2700.0, sample_rate), y)
            y = (y + np.float32(spec.nasal_presence) * np.tanh(nasal * 1.9)).astype(np.float32)
        if spec.raspy_bite > 0.04:
            rasp = _filt(_sos_band(1750.0, 3800.0, sample_rate), y)
            y = (y + np.float32(spec.raspy_bite) * np.tanh(rasp * 2.1)).astype(np.float32)

    if apply_syllabic:
        y = _transfer_utterance_syllabic_behavior(
            y, src_slice, sample_rate=sample_rate, strength=syllabic_strength
        )

    if apply_deess:
        sib = _filt(_sos_band(5500.0, 9200.0, sample_rate), y)
        if sib.size == y.size and _rms(sib) > 1e-8:
            win_sib = max(1, int(0.006 * sample_rate))
            kern = np.ones(win_sib, dtype=np.float32) / float(win_sib)
            sib_env = np.sqrt(np.convolve(sib * sib, kern, mode="same") + 1e-12)
            sib_thr = _rms(y) * 0.42
            sib_atten = np.where(
                sib_env > sib_thr, (sib_thr / (sib_env + 1e-9)) * 0.65, 0.0
            ).astype(np.float32)
            y = (y - sib * sib_atten).astype(np.float32)

    if apply_room_ir and room_ir is not None and room_ir.size > 1:
        y = _convolve_same(y, room_ir)

    return _match_rms(y, in_rms)


def _apply_character_voice_model_and_behavior(
    clip: np.ndarray,
    src_slice: np.ndarray,
    fir: np.ndarray,
    room_ir: np.ndarray,
    speaker_id: str = "spk_00",
    utterance_gain_db: float = 0.0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    already_preprocessed: bool = False,
) -> np.ndarray:
    """Apply CharacterVoiceModel FIR and utterance loudness behavior."""
    clip = _sanitize_audio(clip)
    if clip.size < MIN_CLIP_SAMPLES:
        return clip
    in_rms = _rms(clip)
    y = (
        clip
        if already_preprocessed
        else _apply_pre_model_glottal_and_behavior(clip, src_slice, room_ir, speaker_id, sample_rate)
    )
    if fir is not None and fir.size > 1:
        y = _convolve_same(y, fir)
    dyn_lin = float(10.0 ** (float(np.clip(utterance_gain_db, -UTT_DYN_CLIP_DB, UTT_DYN_CLIP_DB)) / 20.0))
    y = _match_rms(y, in_rms * dyn_lin)
    return _limit_peak(y, PEAK_CEILING)


def transfer_utterance_prosody(
    synth_clip: np.ndarray,
    src_clip: np.ndarray,
    speaker_target_f0: float = DEFAULT_SPEAKER_F0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    transfer_f0: bool = True,
    speaker_id: str = "spk_00",
) -> np.ndarray:
    """Transfer source speaker F0 register/inflection and spectral envelope onto a synthesized clip."""
    out = _owned(synth_clip)
    src = _sanitize_audio(src_clip)
    if out.size < int(MIN_PROSODY_AUDIO_SEC * sample_rate):
        return out

    if transfer_f0:
        out, _ = _transfer_f0_register(out, src, speaker_target_f0, sample_rate)

    if src.size >= MIN_ERB_SAMPLES and out.size >= MIN_ERB_SAMPLES:
        room_ir = _build_room_early_reflections_ir(sample_rate)
        pre = _apply_pre_model_glottal_and_behavior(out, src, room_ir, speaker_id, sample_rate)
        try:
            t_erb = _call_flexible(
                extract_erb_frame_matrix, src, sample_rate, thr_db=-42.0, n_fft=FIR_N_FFT, n_erb=FIR_N_ERB
            )
            s_erb = _call_flexible(
                extract_erb_frame_matrix, pre, sample_rate, thr_db=-42.0, n_fft=FIR_N_FFT, n_erb=FIR_N_ERB
            )
            _, _, erb_delta = _call_flexible(
                train_character_voice_model,
                t_erb,
                s_erb,
                speaker_id,
                epochs=TRAIN_EPOCHS_UTT,
            )
            fir = _design_minphase_fir_from_erb_delta(
                np.asarray(erb_delta), sample_rate=sample_rate, max_db=FIR_MAX_DB_UTT
            )
            out = _apply_character_voice_model_and_behavior(
                pre,
                src,
                fir,
                room_ir,
                speaker_id=speaker_id,
                sample_rate=sample_rate,
                already_preprocessed=True,
            )
        except Exception:
            _LOG.debug("per-utterance timbre train failed for %s", speaker_id, exc_info=True)
            out = pre

    return _limit_peak(_sanitize_audio(out), PEAK_CEILING)


# ---------------------------------------------------------------------------
# Loudness / ERB training
# ---------------------------------------------------------------------------


def _active_rms_db(x: np.ndarray, sr: int) -> float:
    x = _sanitize_audio(x)
    win = max(1, int(0.025 * sr))
    if x.size < win * 2:
        return _rms_db(x)
    n = x.size // win
    fr = x[: n * win].reshape(n, win)
    r = np.sqrt(np.mean(fr * fr, axis=1)) + 1e-9
    db = 20.0 * np.log10(r)
    act = db > (float(np.max(db)) - 30.0)
    if not np.any(act):
        return _rms_db(x)
    return float(20.0 * np.log10(float(np.sqrt(np.mean(r[act] ** 2)))))


def analyze_prosody_match(
    synth: np.ndarray,
    src: np.ndarray,
    sample_rate: int,
) -> ProsodyScore:
    s = _sanitize_audio(synth)
    ref = _sanitize_audio(src)
    loud_err = 0.0
    if _is_useful(s, MIN_ERB_SAMPLES) and _is_useful(ref, int(MIN_SLICE_SEC * sample_rate)):
        loud_err = _active_rms_db(s, sample_rate) - _active_rms_db(ref, sample_rate)
    peak = float(np.max(np.abs(s))) if s.size else 0.0
    return ProsodyScore(loudness_err_db=float(loud_err), peak=peak, rms_db=_rms_db(s))


def _extract_target_erb(
    pooled_src: np.ndarray,
    sr: int,
    speaker_id: str,
    noise_floor: Any,
    settings: ProsodySettings,
) -> np.ndarray | None:
    if pooled_src.size < MIN_ERB_SAMPLES:
        return None
    spec = _GlottalSpec.for_speaker(speaker_id)
    try:
        erb = _call_flexible(
            extract_erb_frame_matrix,
            pooled_src,
            sr,
            n_fft=settings.n_fft,
            n_erb=settings.n_erb,
            thr_db=spec.isolation_thr_db,
            denoise_floor=noise_floor,
        )
        arr = np.asarray(erb, dtype=np.float32)
        return arr if arr.size else None
    except Exception:
        _LOG.debug("target ERB extract failed for %s", speaker_id, exc_info=True)
        return None


def _extract_synth_erb(
    pooled_syn: np.ndarray,
    sr: int,
    settings: ProsodySettings,
) -> np.ndarray | None:
    if pooled_syn.size < MIN_ERB_SAMPLES:
        return None
    try:
        erb = _call_flexible(
            extract_erb_frame_matrix,
            pooled_syn,
            sr,
            n_fft=settings.n_fft,
            n_erb=settings.n_erb,
            thr_db=ERB_SYN_THR_DB,
        )
        arr = np.asarray(erb, dtype=np.float32)
        return arr if arr.size else None
    except Exception:
        _LOG.debug("synth ERB extract failed", exc_info=True)
        return None


def _fir_paths(voices_dir: Path, slug: str, speaker_id: str, lang: str) -> tuple[Path, Path, Path]:
    stem = f"{slug}_{speaker_id}_{lang}_{STAGE_ALGO_VERSION}"
    return (
        voices_dir / f"{stem}_fir.npy",
        voices_dir / f"{stem}_meta.json",
        voices_dir / f"{stem}_model.pt",
    )


def _try_load_fir(
    voices_dir: Path | None,
    slug: str,
    speaker_id: str,
    lang: str,
    erb_sig: str,
    sample_rate: int,
) -> AudioBuffer | None:
    if voices_dir is None:
        return None
    fir_p, meta_p, _ckpt_p = _fir_paths(voices_dir, slug, speaker_id, lang)
    if not (fir_p.exists() and meta_p.exists()):
        return None
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if (
            meta.get("algo") != STAGE_ALGO_VERSION
            or meta.get("speaker_id") != speaker_id
            or meta.get("lang") != lang
            or meta.get("erb_sig") != erb_sig
            or int(meta.get("sample_rate", -1)) != int(sample_rate)
        ):
            return None
        fir = np.load(str(fir_p)).astype(np.float32)
        if fir.ndim != 1 or fir.size < 17:
            return None
        return np.ascontiguousarray(fir, dtype=np.float32)
    except Exception:
        _LOG.debug("FIR cache miss/corrupt for %s/%s", lang, speaker_id, exc_info=True)
        return None


def _persist_speaker_model(
    voices_dir: Path,
    spec: _GlottalSpec,
    speaker_id: str,
    lang: str,
    fir: np.ndarray,
    erb_sig: str,
    sample_rate: int,
    final_loss: Any,
    n_frames: int,
    model: Any,
    write_torch: bool,
) -> dict[str, Any]:
    fir_p, meta_p, ckpt_p = _fir_paths(voices_dir, spec.slug, speaker_id, lang)
    voices_dir.mkdir(parents=True, exist_ok=True)
    tmp_fir = fir_p.with_suffix(fir_p.suffix + ".tmp")
    np.save(str(tmp_fir), np.ascontiguousarray(fir, dtype=np.float32))
    # np.save appends .npy if missing; force our name.
    saved = Path(str(tmp_fir) + ".npy") if not tmp_fir.exists() and Path(str(tmp_fir) + ".npy").exists() else tmp_fir
    if saved.exists():
        _atomic_replace(saved, fir_p)
    meta = {
        "algo": STAGE_ALGO_VERSION,
        "speaker_id": speaker_id,
        "character_name": spec.name,
        "lang": lang,
        "erb_sig": erb_sig,
        "sample_rate": int(sample_rate),
        "final_loss": float(final_loss) if isinstance(final_loss, (int, float, np.floating)) else str(final_loss),
        "video_training_frames": int(n_frames),
        "trained_epochs": TRAIN_EPOCHS,
    }
    _atomic_write_text(meta_p, json.dumps(meta, indent=2, ensure_ascii=False))
    if write_torch and model is not None:
        try:
            import torch

            payload = {
                "speaker_id": speaker_id,
                "character_name": spec.name,
                "lang": lang,
                "algo": STAGE_ALGO_VERSION,
                "state_dict": model.state_dict() if hasattr(model, "state_dict") else {},
                "learned_fir": fir,
                "final_loss": final_loss,
            }
            tmp_pt = ckpt_p.with_suffix(".pt.tmp")
            torch.save(payload, str(tmp_pt))
            _atomic_replace(tmp_pt, ckpt_p)
            meta["checkpoint"] = str(ckpt_p)
        except Exception:
            _LOG.debug("torch checkpoint save skipped for %s", speaker_id, exc_info=True)
    meta["fir"] = str(fir_p)
    return meta


def _train_one_fir(
    target_erb: np.ndarray,
    synth_erb: np.ndarray,
    speaker_id: str,
    sample_rate: int,
    max_db: float,
    settings: ProsodySettings,
) -> tuple[AudioBuffer | None, Any, Any]:
    t = np.asarray(target_erb, dtype=np.float64)
    s = np.asarray(synth_erb, dtype=np.float64)
    if t.ndim != 2 or s.ndim != 2 or t.shape[0] == 0 or s.shape[0] == 0 or t.shape[1] != s.shape[1]:
        return None, None, 0.0
    # Frame-count independent: the source reference and synth pool rarely share a frame
    # count, so compare mean per-ERB-band spectral signatures rather than elementwise.
    mean_gap = np.mean(t, axis=0) - np.mean(s, axis=0)
    if float(np.max(np.abs(mean_gap))) < FIR_SKIP_ABS:
        return None, None, 0.0
    try:
        with _TRAIN_LOCK:
            model, final_loss, learned = _call_flexible(
                train_character_voice_model,
                target_erb,
                synth_erb,
                speaker_id=speaker_id,
                epochs=settings.train_epochs,
                lr=settings.train_lr,
            )
        delta = np.asarray(learned)
        if delta.size == 0 or float(np.max(np.abs(delta))) < FIR_SKIP_ABS:
            return None, model, final_loss
        fir = _design_minphase_fir_from_erb_delta(
            delta,
            sample_rate=sample_rate,
            n_fft=settings.n_fft,
            n_taps=settings.n_taps,
            max_db=max_db,
        )
        return fir, model, final_loss
    except Exception:
        _LOG.warning("CharacterVoiceModel train failed for %s", speaker_id, exc_info=True)
        return None, None, None


def _train_speaker_firs(
    *,
    spk_src: Mapping[str, Sequence[np.ndarray]],
    spk_syn: Mapping[str, Sequence[np.ndarray]],
    lang: str,
    sr: int,
    noise_floor: Any,
    settings: ProsodySettings,
    voices_dir: Path | None,
    telemetry: ProsodyTelemetry,
    max_db: float,
    target_erb_cache: dict[str, np.ndarray],
) -> tuple[dict[str, AudioBuffer], dict[str, Any]]:
    firs: dict[str, AudioBuffer] = {}
    report: dict[str, Any] = {}
    if not settings.apply_timbre_fir:
        return firs, report

    for spk_id, syn_list in spk_syn.items():
        if spk_id not in spk_src:
            continue
        pooled_src = _pool_chunks(spk_src[spk_id], sr, settings.max_train_audio_sec)
        pooled_syn = _pool_chunks(syn_list, sr, settings.max_train_audio_sec)
        if pooled_src.size < MIN_ERB_SAMPLES or pooled_syn.size < MIN_ERB_SAMPLES:
            continue
        t_erb = target_erb_cache.get(spk_id)
        if t_erb is None:
            t_erb = _extract_target_erb(pooled_src, sr, spk_id, noise_floor, settings)
            if t_erb is not None:
                target_erb_cache[spk_id] = t_erb
        if t_erb is None:
            continue
        s_erb = _extract_synth_erb(pooled_syn, sr, settings)
        if s_erb is None:
            continue
        spec = _GlottalSpec.for_speaker(spk_id)
        erb_sig = _erb_signature(t_erb) + ":" + _erb_signature(s_erb)
        loaded = (
            _try_load_fir(voices_dir, spec.slug, spk_id, lang, erb_sig, sr)
            if settings.reuse_checkpoints
            else None
        )
        if loaded is not None:
            firs[spk_id] = loaded
            telemetry.ckpt_hits += 1
            continue
        fir, model, loss = _train_one_fir(t_erb, s_erb, spk_id, sr, max_db, settings)
        if fir is None:
            telemetry.fir_identity += 1
            continue
        firs[spk_id] = fir
        telemetry.trained += 1
        if voices_dir is not None and settings.write_checkpoints:
            try:
                n_frames = int(np.asarray(t_erb).shape[0]) if np.asarray(t_erb).ndim else int(np.asarray(t_erb).size)
                report[f"{lang}:{spk_id}"] = _persist_speaker_model(
                    voices_dir,
                    spec,
                    spk_id,
                    lang,
                    fir,
                    erb_sig,
                    sr,
                    loss,
                    n_frames,
                    model,
                    settings.write_torch_ckpt,
                )
            except Exception:
                _LOG.debug("checkpoint persist failed for %s", spk_id, exc_info=True)
    return firs, report


def _finish_clip(
    y: np.ndarray,
    settings: ProsodySettings,
) -> AudioBuffer:
    y = _limit_peak(_sanitize_audio(y), settings.peak_ceiling)
    return _micro_fade(y, settings.sample_rate, settings.micro_fade_ms)


def _apply_loudness_behavior_only(
    project: DubProject,
    source_samples: np.ndarray,
    synth_buffers: dict[tuple[str, str], np.ndarray],
    sr: int,
    settings: ProsodySettings | None = None,
    work_dir: Path | None = None,
    telemetry: ProsodyTelemetry | None = None,
) -> dict[tuple[str, str], np.ndarray]:
    """RVC voices already carry timbre; match channel tilt + per-utterance loudness to the video."""
    settings = settings or ProsodySettings.from_sources(project, None, work_dir)
    telemetry = telemetry or ProsodyTelemetry()
    source = _sanitize_audio(source_samples)
    utt_map = {u.utt_id: u for u in project.utterances}
    src_db: dict[str, float] = {}
    spk_src: dict[str, list[np.ndarray]] = {}
    min_n = int(MIN_SLICE_SEC * sr)
    for u in project.utterances:
        chunk = _slice_source(source, u.start_sec, u.end_sec, sr)
        if chunk.size >= min_n:
            src_db[u.utt_id] = _active_rms_db(chunk, sr)
            spk_src.setdefault(u.speaker_id, []).append(chunk)

    try:
        noise_floor = _call_flexible(
            estimate_stationary_noise_floor, source, sr, n_fft=settings.n_fft
        )
    except Exception:
        noise_floor = None

    voices_dir = (work_dir.parent / "voices") if work_dir is not None else None
    out: dict[LangUttKey, np.ndarray] = {}
    target_erb_cache: dict[str, np.ndarray] = {}

    for track in project.tracks:
        lang = track.target_lang
        spk_dub: dict[str, list[np.ndarray]] = {}
        for seg in track.segments:
            clip = synth_buffers.get((lang, seg.utt_id))
            u = utt_map.get(seg.utt_id)
            if clip is not None and clip.size >= MIN_ERB_SAMPLES and u is not None:
                spk_dub.setdefault(u.speaker_id, []).append(_sanitize_audio(clip))
        fir_by_spk, _ = _train_speaker_firs(
            spk_src=spk_src,
            spk_syn=spk_dub,
            lang=lang,
            sr=sr,
            noise_floor=noise_floor,
            settings=settings,
            voices_dir=voices_dir,
            telemetry=telemetry,
            max_db=settings.rvc_max_erb_db,
            target_erb_cache=target_erb_cache,
        )
        for seg in track.segments:
            key = (lang, seg.utt_id)
            clip = synth_buffers.get(key)
            if clip is None or clip.size == 0:
                continue
            y = _owned(clip)
            u0 = utt_map.get(seg.utt_id)
            fir = fir_by_spk.get(u0.speaker_id) if u0 is not None else None
            if fir is not None:
                y = _convolve_same(y, fir)
                telemetry.fir_applied += 1
            if settings.match_utterance_loudness and seg.utt_id in src_db:
                gain_db = src_db[seg.utt_id] - _active_rms_db(y, sr)
                y = y * np.float32(10.0 ** (float(np.clip(gain_db, -LOUDNESS_CLIP_DB, LOUDNESS_CLIP_DB)) / 20.0))
                telemetry.loudness += 1
            out[key] = _finish_clip(y, settings)

    for key, clip in synth_buffers.items():
        if key not in out:
            out[key] = _finish_clip(_owned(clip), settings)
            telemetry.passthrough += 1
    return out


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------


def _persist_ledger(path: Path, telemetry: ProsodyTelemetry, rows: list[dict[str, Any]]) -> None:
    payload = {"version": STAGE_ALGO_VERSION, "telemetry": telemetry.as_dict(), "clips": rows}
    try:
        _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False))
    except Exception:
        _LOG.debug("prosody ledger write failed: %s", path, exc_info=True)


# ---------------------------------------------------------------------------
# OpenVoice V2 zero-shot timbre cloning (per real on-screen speaker)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _cached_identity_layer(
    sample_rate: int, tau: float, min_cosine: float, best_of: int
) -> Any:
    from autodub.voices.identity_layer import IdentityLayer

    return IdentityLayer(
        sample_rate=sample_rate,
        tau=tau,
        min_cosine=min_cosine,
        best_of=best_of,
    )


def _tcc_identity_layer(sr: int, settings: ProsodySettings) -> Any | None:
    """Return the ONNX IdentityLayer only when it has a real converter model."""
    try:
        layer = _cached_identity_layer(
            int(sr),
            float(settings.openvoice_tau),
            float(settings.openvoice_min_similarity),
            int(settings.openvoice_best_of),
        )
        return layer if layer.converter_kind() == "tcc-onnx" else None
    except Exception:
        _LOG.debug("TCC IdentityLayer unavailable", exc_info=True)
        return None


def _finish_clone_clip(
    cloned: AudioBuffer, clip: AudioBuffer, dyn_db: float
) -> AudioBuffer:
    """Restore exact carrier length and level after any converter backend."""
    # The vocoder drops up to one analysis frame (~12 ms at 48 kHz).  That is
    # below the old 3% gate but still a real timeline drift, so always restore
    # the exact carrier length (a <0.2% stretch, inaudible).
    if cloned.size != clip.size:
        cloned = _fit_sample_count(cloned, clip.size)
    # Always re-fit to the carrier level; a clone that is a few dB hotter or
    # quieter than the TTS carrier would break the mix even on neutral dyn_db.
    in_rms = _rms(clip)
    dyn_lin = float(
        10.0 ** (float(np.clip(dyn_db, -UTT_DYN_CLIP_DB, UTT_DYN_CLIP_DB)) / 20.0)
    )
    cloned = _match_rms(cloned, in_rms * dyn_lin)
    return _limit_peak(cloned, PEAK_CEILING)


def _apply_openvoice_clone(
    clip: AudioBuffer,
    ref_wavs: Sequence[Path],
    spk_id: str,
    sr: int,
    dyn_db: float,
    settings: ProsodySettings,
    emotion: str = "",
) -> tuple[AudioBuffer | None, dict[str, Any]]:
    """Clone the real speaker's timbre onto the (already pitch-locked) carrier clip.

    OpenVoice changes only tone color and preserves content/pitch/prosody, so the
    Stage-8 pitch lock survives.  The reference bank supplies several clean clips;
    the converter averages their embeddings and (optionally) picks the best of a
    small tau grid by identity cosine.  The 22.05 kHz converter output is resampled
    back to the project rate and re-fit to the input sample count so the timeline
    stays locked.  Returns ``(None, diagnostics)`` on any failure so the caller can
    fall through to the FIR path.

    When OpenVoice is absent but the TCC ONNX converter is installed, the same
    reference bank is routed through :class:`IdentityLayer` instead, with its
    measured 0.60/0.70 identity gate and the 70/30 scene-local bank.
    """
    try:
        refs = [Path(p) for p in ref_wavs if p is not None]
        if not refs:
            return None, {"ok": False, "reason": "no_reference"}

        if not openvoice_clone.available():
            layer = _tcc_identity_layer(sr, settings)
            if layer is None:
                return None, {"ok": False, "reason": "no_converter"}
            cloned, gate = layer.convert(
                clip,
                spk_id,
                refs,
                emotion=emotion or None,
                scene_local_weight=settings.openvoice_scene_local_weight,
            )
            stats: dict[str, Any] = {
                "ok": cloned is not None,
                "backend": "identity-layer-tcc",
                "similarity": round(float(gate.cosine), 4),
                "accepted": bool(gate.accepted),
                "reason": gate.reason,
            }
            if cloned is None or cloned.size < MIN_CLIP_SAMPLES:
                stats["ok"] = False
                stats.setdefault("reason", "empty_output")
                return None, stats
            return _finish_clone_clip(cloned, clip, dyn_db), stats

        cloned = openvoice_clone.convert_to_speaker(
            clip,
            sr,
            spk_id,
            refs,
            tau=settings.openvoice_tau,
            best_of=settings.openvoice_best_of,
            verify=settings.openvoice_verify,
            min_similarity=settings.openvoice_min_similarity,
            tau_grid=settings.openvoice_tau_grid or None,
            voices_dir=refs[0].parent,
            discriminative_weight=settings.openvoice_discriminative_weight,
            accent_flavour=settings.openvoice_accent_flavour,
            emotion=emotion,
            scene_local_weight=settings.openvoice_scene_local_weight,
        )
        stats = openvoice_clone.last_conversion()
        if cloned is None:
            return None, stats or {"ok": False, "reason": "empty_output"}
        if cloned.size < MIN_CLIP_SAMPLES:
            reason = dict(stats) if stats else {}
            reason.update(ok=False, reason="empty_output")
            return None, reason
        return _finish_clone_clip(cloned, clip, dyn_db), stats
    except Exception:
        _LOG.warning("Voice clone failed for %s", spk_id, exc_info=True)
        return None, {"ok": False, "reason": "exception"}


# ---------------------------------------------------------------------------
# Stage entry
# ---------------------------------------------------------------------------


def run_prosody(
    project: DubProject,
    source_samples: np.ndarray,
    synth_buffers: dict[tuple[str, str], np.ndarray],
    config: AutoDubConfig,
    work_dir: Path | None = None,
) -> tuple[DubProject, dict[tuple[str, str], np.ndarray]]:
    """Self-train CharacterVoiceModels on the video's voices and transfer pitch & behavior."""
    ModelResidencyManager.instance().acquire("openvoice-v2", compute_type="fp16")
    wdir = Path(work_dir) if work_dir is not None else None
    settings = ProsodySettings.from_sources(project, config, wdir)
    sr = settings.sample_rate
    source = _sanitize_audio(source_samples)
    telemetry = ProsodyTelemetry()

    if settings.rvc_shortcut:
        out = _apply_loudness_behavior_only(
            project, source, synth_buffers, sr, settings=settings, work_dir=wdir, telemetry=telemetry
        )
        if wdir is not None and settings.write_scorecard:
            _persist_ledger(wdir / "prosody_ledger.json", telemetry, [])
        return project, out

    try:
        noise_floor = _call_flexible(estimate_stationary_noise_floor, source, sr, n_fft=settings.n_fft)
    except Exception:
        _LOG.debug("noise-floor estimate failed", exc_info=True)
        noise_floor = None
    room_ir = _build_room_early_reflections_ir(sr) if settings.apply_room_ir else _identity_fir(8)

    voices_dir = (wdir.parent / "voices") if wdir is not None else None
    if voices_dir is not None:
        voices_dir.mkdir(parents=True, exist_ok=True)

    ov_enabled = bool(
        settings.use_neural
        and settings.openvoice_clone
        and voices_dir is not None
        and (
            openvoice_clone.available()
            or _tcc_identity_layer(sr, settings) is not None
        )
    )
    if settings.openvoice_clone and not ov_enabled:
        _LOG.info(
            "Voice clone requested but unavailable (OpenVoice/TCC weights missing); using FIR timbre"
        )

    ref_clip_cache: dict[str, list[Path]] = {}

    def speaker_refs(spk_id: str) -> list[Path]:
        if spk_id not in ref_clip_cache:
            ref_clip_cache[spk_id] = (
                find_reference_clips(voices_dir, spk_id) if ov_enabled else []
            )
        return ref_clip_cache[spk_id]

    utt_map = {u.utt_id: u for u in project.utterances}
    spk_map = {s.speaker_id: s for s in project.speakers}

    spk_src_chunks: dict[str, list[np.ndarray]] = {}
    utt_src_rms_db: dict[str, float] = {}
    spk_rms_list: dict[str, list[float]] = {}
    utt_src: dict[str, AudioBuffer] = {}
    min_n = int(MIN_SLICE_SEC * sr)
    for utt in project.utterances:
        chunk = _slice_source(source, utt.start_sec, utt.end_sec, sr)
        utt_src[utt.utt_id] = chunk
        if chunk.size >= min_n:
            spk_src_chunks.setdefault(utt.speaker_id, []).append(chunk)
            rms_db = _rms_db(chunk)
            utt_src_rms_db[utt.utt_id] = rms_db
            spk_rms_list.setdefault(utt.speaker_id, []).append(rms_db)

    all_rms = [v for vals in spk_rms_list.values() for v in vals]
    scene_med_rms_db = float(np.median(all_rms)) if all_rms else DEFAULT_SCENE_RMS_DB

    # EmotionCurve (M6): intensity scales the prosody transfer strengths.
    from autodub.stages.emotion import EmotionCurve

    base_pitch = _pfloat(config, "pitch_transfer_strength", 0.85, 0.0, 1.0)
    base_energy = _pfloat(config, "energy_transfer_strength", 0.75, 0.0, 1.0)
    emotion_curve = EmotionCurve()
    utt_strengths: dict[str, tuple[float, float]] = {}
    for utt in project.utterances:
        s0 = max(0, int(round(float(utt.start_sec) * sr)))
        s1 = min(source.size, int(round(float(utt.end_sec) * sr)))
        frame = emotion_curve.analyze(source[s0:s1], sr)
        utt_strengths[utt.utt_id] = EmotionCurve.transfer_strengths(frame, base_pitch, base_energy)
        utt.prosody.emotion_tag = frame.label

    target_erb_cache: dict[str, np.ndarray] = {}
    for spk_id, chunks in spk_src_chunks.items():
        pooled = _pool_chunks(chunks, sr, settings.max_train_audio_sec)
        erb = _extract_target_erb(pooled, sr, spk_id, noise_floor, settings)
        if erb is not None:
            target_erb_cache[spk_id] = erb

    trained_models_report: dict[str, Any] = {}
    out_buffers: dict[LangUttKey, np.ndarray] = {}
    score_rows: list[dict[str, Any]] = []

    for track in project.tracks:
        lang = track.target_lang
        pre_buffers: dict[LangUttKey, AudioBuffer] = {}
        raw_buffers: dict[LangUttKey, AudioBuffer] = {}
        spk_syn_chunks: dict[str, list[np.ndarray]] = {}

        for seg in track.segments:
            key: LangUttKey = (lang, seg.utt_id)
            clip = synth_buffers.get(key)
            if clip is None or clip.size == 0:
                continue
            utt = utt_map.get(seg.utt_id)
            spk_id = utt.speaker_id if utt else "spk_00"
            src_slice = utt_src.get(seg.utt_id, np.zeros(0, dtype=np.float32))
            y = _owned(clip)
            try:
                if (not settings.use_neural) and settings.apply_contour_f0:
                    spk = spk_map.get(spk_id)
                    avg = float(getattr(spk, "avg_pitch_hz", 0.0) or 0.0) if spk is not None else 0.0
                    spec = _GlottalSpec.for_speaker(spk_id)
                    f0 = avg if avg > MIN_VALID_SPEAKER_F0 else spec.f0_default
                    pitch_s, _energy_s = utt_strengths.get(seg.utt_id, (base_pitch, base_energy))
                    y, did = _transfer_f0_register(y, src_slice, f0, sr, pitch_strength=pitch_s)
                    if did:
                        telemetry.f0_transferred += 1
                # Keep the clean pitch-locked carrier for OpenVoice: the clone
                # backend changes timbre itself, so the synthetic room IR and
                # glottal colour would only smear the identity it is learning.
                raw = y
                pre = _apply_pre_model_glottal_and_behavior(
                    y,
                    src_slice,
                    room_ir,
                    spk_id,
                    sr,
                    apply_glottal=settings.apply_glottal,
                    apply_syllabic=settings.apply_syllabic,
                    apply_deess=settings.apply_deess,
                    apply_room_ir=settings.apply_room_ir,
                    syllabic_strength=settings.syllabic_strength
                    * utt_strengths.get(seg.utt_id, (base_pitch, base_energy))[1],
                )
                telemetry.glottal += 1
                if settings.apply_syllabic and src_slice.size >= min_n:
                    telemetry.syllabic += 1
            except Exception:
                _LOG.warning("pre-model failed for %s/%s", lang, seg.utt_id, exc_info=True)
                telemetry.failures += 1
                raw = _owned(clip)
                pre = raw
            raw_buffers[key] = raw
            pre_buffers[key] = pre
            if pre.size >= MIN_ERB_SAMPLES:
                spk_syn_chunks.setdefault(spk_id, []).append(pre)

        spk_fir, report = _train_speaker_firs(
            spk_src=spk_src_chunks,
            spk_syn=spk_syn_chunks,
            lang=lang,
            sr=sr,
            noise_floor=noise_floor,
            settings=settings,
            voices_dir=voices_dir,
            telemetry=telemetry,
            max_db=settings.max_erb_db,
            target_erb_cache=target_erb_cache,
        )
        trained_models_report.update(report)

        for seg in track.segments:
            key = (lang, seg.utt_id)
            pre_clip = pre_buffers.get(key)
            if pre_clip is None or pre_clip.size == 0:
                continue
            raw_clip = raw_buffers.get(key, pre_clip)
            utt = utt_map.get(seg.utt_id)
            spk_id = utt.speaker_id if utt else "spk_00"
            src_slice = utt_src.get(seg.utt_id, np.zeros(0, dtype=np.float32))
            u_db = utt_src_rms_db.get(seg.utt_id, scene_med_rms_db)
            dyn_db = float(np.clip((u_db - scene_med_rms_db) * settings.utt_dyn_scale, -settings.utt_dyn_clip_db, settings.utt_dyn_clip_db))
            if not settings.match_utterance_loudness:
                dyn_db = 0.0
            fir = spk_fir.get(spk_id)
            refs = speaker_refs(spk_id)
            clone_stats: dict[str, Any] = {}
            clone_used = False
            try:
                ov_y: AudioBuffer | None = None
                if ov_enabled and refs:
                    telemetry.clone_attempts += 1
                    clone_src = raw_clip if settings.openvoice_clean_path else pre_clip
                    ov_y, clone_stats = _apply_openvoice_clone(
                        clone_src,
                        refs,
                        spk_id,
                        sr,
                        dyn_db,
                        settings,
                        emotion=(utt.prosody.emotion_tag if utt else ""),
                    )
                if ov_y is not None:
                    y = ov_y
                    telemetry.cloned += 1
                    clone_used = True
                    sim = clone_stats.get("similarity")
                    if isinstance(sim, (int, float)):
                        telemetry.clone_similarity_sum += float(sim)
                        telemetry.clone_similarity_n += 1
                else:
                    if ov_enabled and refs:
                        if clone_stats.get("reason") == "verification_failed":
                            telemetry.clone_rejected += 1
                        else:
                            telemetry.clone_failed += 1
                    if fir is not None:
                        y = _apply_character_voice_model_and_behavior(
                            pre_clip,
                            src_slice,
                            fir,
                            room_ir,
                            speaker_id=spk_id,
                            utterance_gain_db=dyn_db,
                            sample_rate=sr,
                            already_preprocessed=True,
                        )
                        telemetry.fir_applied += 1
                    else:
                        y = _apply_character_voice_model_and_behavior(
                            pre_clip,
                            src_slice,
                            _identity_fir(settings.n_taps),
                            room_ir,
                            speaker_id=spk_id,
                            utterance_gain_db=dyn_db,
                            sample_rate=sr,
                            already_preprocessed=True,
                        )
                if settings.match_utterance_loudness:
                    telemetry.loudness += 1
            except Exception:
                _LOG.warning("FIR apply failed for %s/%s", lang, seg.utt_id, exc_info=True)
                telemetry.failures += 1
                y = pre_clip
            y = _finish_clip(y, settings)
            out_buffers[key] = y
            if settings.write_scorecard:
                q = analyze_prosody_match(y, src_slice, sr)
                row: dict[str, Any] = {
                    "lang": lang,
                    "utt": seg.utt_id,
                    "spk": spk_id,
                    "grade": q.grade,
                    "loud_err_db": round(q.loudness_err_db, 2),
                    "peak": round(q.peak, 3),
                    "dyn_db": round(dyn_db, 2),
                }
                if ov_enabled and refs:
                    row["clone"] = "ok" if clone_used else str(clone_stats.get("reason") or "failed")
                    sim = clone_stats.get("similarity")
                    if isinstance(sim, (int, float)):
                        row["clone_sim"] = round(float(sim), 3)
                score_rows.append(row)

    for key, clip in synth_buffers.items():
        if key not in out_buffers:
            out_buffers[key] = _finish_clip(_owned(clip), settings)
            telemetry.passthrough += 1

    if voices_dir is not None and trained_models_report:
        try:
            _atomic_write_text(
                voices_dir / "trained_voice_models.json",
                json.dumps(trained_models_report, indent=2, ensure_ascii=False),
            )
        except Exception:
            _LOG.debug("trained_voice_models.json write failed", exc_info=True)
    if wdir is not None and settings.write_scorecard:
        _persist_ledger(wdir / "prosody_ledger.json", telemetry, score_rows)

    _LOG.info(
        "Stage 9 prosody complete: clips=%d cloned=%d/%d(+%d rejected) fir=%d trained=%d ckpt=%d f0=%d loud=%d fail=%d (%.2fs)",
        len(out_buffers),
        telemetry.cloned,
        telemetry.clone_attempts,
        telemetry.clone_rejected,
        telemetry.fir_applied,
        telemetry.trained,
        telemetry.ckpt_hits,
        telemetry.f0_transferred,
        telemetry.loudness,
        telemetry.failures,
        time.perf_counter() - telemetry.started_mono,
    )
    return project, out_buffers