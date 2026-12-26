"""Clean speaker-reference extraction for zero-shot voice cloning.

The cloning backend (OpenVoice V2 ``ToneColorConverter``) is only as good as the
audio it is given.  Slicing individual 25 ms "loud" frames and concatenating
them introduces clicks, pitch discontinuities, room noise and occasional music
bleed; a long pooled file also lets one noisy scene dominate the speaker
embedding.

This module builds a small bank of *continuous*, de-noised, loudness-normalised
speech clips per speaker and selects the best ones using an SNR / voicing /
speech-density score.  The pooled reference remains a single wav for backwards
compatibility, while the individual clips are what the clone backend should
average over.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.signal import butter, sosfilt

__all__ = [
    "MAX_REFERENCE_CLIP_SEC",
    "MAX_REFERENCE_TOTAL_SEC",
    "MIN_REFERENCE_CLIP_SEC",
    "REFERENCE_ALGO_VERSION",
    "ReferenceClip",
    "build_reference_bank",
    "estimate_noise_rms_db",
    "extract_reference_clips",
    "find_reference_clips",
    "isolate_speaker_reference",
    "load_reference_manifest",
    "save_reference_bank",
]

_LOG = logging.getLogger(__name__)

REFERENCE_ALGO_VERSION = "2.0.0"
DEFAULT_SAMPLE_RATE = 48_000

# A clone needs roughly 10-20 s of clean speech.  Shorter clips are rejected
# when better material exists; longer clips are split so one scene cannot
# dominate the embedding.
MAX_REFERENCE_TOTAL_SEC = 20.0
MAX_REFERENCE_CLIP_SEC = 10.0
MIN_REFERENCE_CLIP_SEC = 0.80
IDEAL_REFERENCE_CLIP_SEC = 5.0
MAX_REFERENCE_CLIPS = 10

FRAME_SEC = 0.010
WINDOW_SEC = 0.025
MIN_GAP_SEC = 0.12
MIN_ACTIVE_RUN_SEC = 0.25
EDGE_PAD_SEC = 0.030
CROSSFADE_SEC = 0.012
# The VAD gate sits this far below the speaker's loud-speech level.  A fixed
# absolute gate (-40 dBFS) silently produced zero references on quietly
# normalised film mixes even though their speech was perfectly clean.
SPEECH_GATE_RANGE_DB = 25.0

TARGET_RMS_DBFS = -18.0
PEAK_CEILING = 0.95
SILENCE_FLOOR_DBFS = -70.0
DEFAULT_ISOLATION_THR_DB = -40.0
NOISE_PERCENTILE = 18.0

F0_MIN_HZ = 65.0
F0_MAX_HZ = 400.0
F0_FRAME_SEC = 0.040
F0_HOP_SEC = 0.020
F0_VOICED_THRESHOLD = 0.38

DENOISE_N_FFT = 2048
DENOISE_HOP = 512
DENOISE_OVERSUBTRACT = 1.05
DENOISE_FLOOR = 0.12

# A single manifest per speaker makes the bank discoverable without guessing
# file-name suffixes.
_MANIFEST_SUFFIX = "_reference_manifest.json"
_MANIFEST_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Value object
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ReferenceClip:
    """One continuous, cleaned speech clip from the source video."""

    samples: np.ndarray
    sample_rate: int
    start_sec: float
    end_sec: float
    score: float
    snr_db: float
    speech_ratio: float
    voiced_ratio: float
    f0_med_hz: float
    peak: float
    path: str = ""

    @property
    def duration_sec(self) -> float:
        return float(self.samples.size) / float(max(1, self.sample_rate))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("samples", None)
        data["duration_sec"] = round(self.duration_sec, 4)
        return data


# ---------------------------------------------------------------------------
# Small DSP helpers (numpy/scipy only so this module is importable without torch)
# ---------------------------------------------------------------------------


def _mono_f32(data: Any) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=tuple(range(1, arr.ndim)))
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(x * x)) + 1e-12)


def _db(value: float) -> float:
    return 20.0 * math.log10(max(float(value), 1e-12))


def _clip_db(x: np.ndarray) -> np.ndarray:
    return np.clip(x, SILENCE_FLOOR_DBFS, 0.0)


def _fade_edges(x: np.ndarray, sample_rate: int, fade_sec: float = 0.010) -> np.ndarray:
    x = _mono_f32(x)
    n = int(round(max(0.0, fade_sec) * sample_rate))
    if n < 2 or x.size < n * 3:
        return x
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    x = x.copy()
    x[:n] *= ramp
    x[-n:] *= ramp[::-1]
    return x


def _highpass(x: np.ndarray, sample_rate: int, cutoff_hz: float = 55.0) -> np.ndarray:
    x = _mono_f32(x)
    if x.size < 64 or sample_rate <= 0:
        return x
    nyq = 0.5 * float(sample_rate)
    if cutoff_hz <= 0.0 or cutoff_hz >= nyq * 0.95:
        return x
    try:
        sos = butter(3, cutoff_hz / nyq, btype="highpass", output="sos")
        return np.ascontiguousarray(sosfilt(sos, x), dtype=np.float32)
    except Exception:
        return x


def _normalize(
    x: np.ndarray,
    target_rms_dbfs: float = TARGET_RMS_DBFS,
    peak_ceiling: float = PEAK_CEILING,
) -> np.ndarray:
    x = _mono_f32(x)
    if x.size == 0:
        return x
    target = 10.0 ** (float(target_rms_dbfs) / 20.0)
    current = _rms(x)
    if current > 1e-8:
        x = x * np.float32(target / current)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > peak_ceiling:
        x = x * np.float32(peak_ceiling / (peak + 1e-12))
    return np.ascontiguousarray(x, dtype=np.float32)


def _frame_rms_db(x: np.ndarray, sample_rate: int) -> tuple[np.ndarray, int]:
    """Return per-hop frame RMS in dBFS and the hop size."""
    x = _mono_f32(x)
    hop = max(1, int(round(FRAME_SEC * sample_rate)))
    win = max(hop, int(round(WINDOW_SEC * sample_rate)))
    if x.size == 0:
        return np.zeros(1, dtype=np.float32), hop
    if x.size < win:
        return np.asarray([_db(_rms(x))], dtype=np.float32), hop
    n = 1 + (x.size - win) // hop
    # Cumulative sum is much faster than a Python loop over frames.
    sq = np.concatenate([[0.0], np.cumsum(x * x, dtype=np.float64)])
    starts = np.arange(n) * hop
    energy = (sq[starts + win] - sq[starts]) / float(win)
    return (20.0 * np.log10(np.maximum(energy, 1e-12))).astype(np.float32), hop


def _runs_from_mask(
    mask: np.ndarray,
    hop_sec: float,
    *,
    min_gap_sec: float = MIN_GAP_SEC,
    min_run_sec: float = MIN_ACTIVE_RUN_SEC,
) -> list[tuple[float, float]]:
    """Bridge short inactive gaps, then return [(start_sec, end_sec), ...]."""
    if mask.size == 0:
        return []
    mask = np.asarray(mask, dtype=bool).copy()
    max_gap = max(0, int(round(min_gap_sec / max(1e-6, hop_sec))))
    if max_gap > 0:
        i = 0
        n = mask.size
        while i < n:
            if mask[i]:
                i += 1
                continue
            j = i
            while j < n and not mask[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= max_gap:
                mask[i:j] = True
            i = j
    min_run = max(1, int(round(min_run_sec / max(1e-6, hop_sec))))
    runs: list[tuple[float, float]] = []
    i = 0
    n = mask.size
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i + 1
        while j < n and mask[j]:
            j += 1
        if j - i >= min_run:
            runs.append((float(i) * hop_sec, float(j) * hop_sec))
        i = j
    return runs


def estimate_noise_rms_db(
    samples: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    percentile: float = NOISE_PERCENTILE,
) -> float:
    """Robust stationary-noise level from the quietest frames of a recording."""
    db, _hop = _frame_rms_db(samples, sample_rate)
    if db.size == 0:
        return SILENCE_FLOOR_DBFS
    return float(np.percentile(db, float(np.clip(percentile, 1.0, 40.0))))


def estimate_noise_magnitude(
    samples: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    n_fft: int = DENOISE_N_FFT,
    percentile: float = 25.0,
) -> np.ndarray | None:
    """Per-bin noise magnitude from quiet frames (for spectral gating)."""
    x = _mono_f32(samples)
    hop = max(1, n_fft // 4)
    if x.size < n_fft * 2:
        return None
    n = 1 + (x.size - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx]
    db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + 1e-12)
    quiet = frames[db <= np.percentile(db, float(np.clip(percentile, 2.0, 50.0)))]
    if quiet.shape[0] < 2:
        return None
    window = np.hanning(n_fft).astype(np.float32)
    mags = np.abs(np.fft.rfft(quiet * window, axis=1))
    return np.median(mags, axis=0).astype(np.float32)


def _spectral_denoise(
    samples: np.ndarray,
    sample_rate: int,
    *,
    noise_magnitude: np.ndarray | None = None,
    n_fft: int = DENOISE_N_FFT,
    over_subtract: float = DENOISE_OVERSUBTRACT,
    floor_gain: float = DENOISE_FLOOR,
) -> np.ndarray:
    """Gentle STFT spectral subtraction with time/frequency mask smoothing."""
    x = _mono_f32(samples)
    if x.size < n_fft * 2:
        return x
    hop = max(1, n_fft // 4)
    # Pad both ends with reflected audio so every output sample (including the
    # first/last < n_fft inputs) has full overlap-add window coverage.  Tail-only
    # padding left a near-zero head norm, which amplified the first samples into
    # an audible click.
    xpad = np.pad(x, (n_fft, n_fft), mode="reflect")
    n = 1 + (xpad.size - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    frames = xpad[idx] * np.hanning(n_fft).astype(np.float32)[None, :]
    spec = np.fft.rfft(frames, axis=1)
    mag = np.abs(spec)
    phase = spec / (mag + 1e-9)

    if (
        noise_magnitude is not None
        and np.asarray(noise_magnitude).shape == (n_fft // 2 + 1,)
        and np.any(noise_magnitude)
    ):
        noise = np.asarray(noise_magnitude, dtype=np.float32)
    else:
        noise = np.percentile(mag, 22.0, axis=0).astype(np.float32)

    clean = np.maximum(mag - np.float32(over_subtract) * noise[None, :], mag * np.float32(floor_gain))
    gain = clean / (mag + 1e-9)

    # Smooth the gain mask so isolated bins do not turn into "musical noise".
    try:
        from scipy.ndimage import uniform_filter1d

        gain = uniform_filter1d(gain, size=3, axis=0, mode="nearest")
        gain = uniform_filter1d(gain, size=3, axis=1, mode="nearest")
    except Exception:
        pass
    gain = np.clip(gain, np.float32(floor_gain), 1.0).astype(np.float32)
    rec = np.fft.irfft(spec * gain, n=n_fft, axis=1).astype(np.float32)
    rec *= np.hanning(n_fft).astype(np.float32)[None, :]

    out = np.zeros(xpad.size, dtype=np.float32)
    norm = np.zeros(xpad.size, dtype=np.float32)
    win_sq = np.hanning(n_fft).astype(np.float32) ** 2
    for i in range(n):
        s = i * hop
        out[s : s + n_fft] += rec[i]
        norm[s : s + n_fft] += win_sq
    valid = norm > 1e-6
    out[valid] /= norm[valid]
    return np.ascontiguousarray(out[n_fft : n_fft + x.size], dtype=np.float32)


def _f0_track(
    samples: np.ndarray,
    sample_rate: int,
    *,
    fmin: float = F0_MIN_HZ,
    fmax: float = F0_MAX_HZ,
) -> np.ndarray:
    """Vectorised FFT-autocorrelation F0 track (0 for unvoiced frames)."""
    x = _mono_f32(samples)
    frame = max(64, int(round(F0_FRAME_SEC * sample_rate)))
    hop = max(1, int(round(F0_HOP_SEC * sample_rate)))
    if x.size < frame:
        return np.zeros(0, dtype=np.float32)
    n = 1 + (x.size - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx]
    frames = frames - np.mean(frames, axis=1, keepdims=True)
    energy = np.mean(frames * frames, axis=1)
    active = energy > 1e-7
    frames = frames * np.hanning(frame).astype(np.float32)[None, :]

    n_fft = 1 << int(math.ceil(math.log2(max(2 * frame, 2))))
    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    ac = np.fft.irfft(spec.real ** 2 + spec.imag ** 2, n=n_fft, axis=1)[:, :frame]
    ac = ac / (ac[:, :1] + 1e-9)

    min_lag = max(2, int(sample_rate / max(fmax, 1.0)))
    max_lag = min(frame - 2, int(sample_rate / max(fmin, 1.0)))
    f0 = np.zeros(n, dtype=np.float32)
    if max_lag <= min_lag:
        return f0
    lag_region = ac[:, min_lag:max_lag]
    best = np.argmax(lag_region, axis=1) + min_lag
    peak = ac[np.arange(n), best]

    # Prefer the first strong local maximum after the zero crossing.  This is
    # the classic safeguard against octave errors in pure autocorrelation.
    for i in np.where(active & (peak >= F0_VOICED_THRESHOLD))[0]:
        row = ac[i]
        d = np.diff(row[: max_lag + 1])
        rising = np.where(d > 0.0)[0]
        if rising.size == 0:
            continue
        start = max(min_lag, int(rising[0]))
        local = start + int(np.argmax(row[start:max_lag]))
        if row[local] >= 0.82 * float(peak[i]):
            best[i] = local
    f0[active & (peak >= F0_VOICED_THRESHOLD)] = (
        float(sample_rate) / np.maximum(best[active & (peak >= F0_VOICED_THRESHOLD)], 1).astype(np.float32)
    )
    return f0


def _f0_stats(samples: np.ndarray, sample_rate: int) -> tuple[float, float]:
    """Return (median F0 Hz, voiced-frame ratio) for a clip."""
    track = _f0_track(samples, sample_rate)
    if track.size == 0:
        return 0.0, 0.0
    voiced = track[track > 0.0]
    ratio = float(voiced.size) / float(track.size)
    if voiced.size == 0:
        return 0.0, ratio
    return float(np.median(voiced)), ratio


def _snr_db(samples: np.ndarray, sample_rate: int, noise_db: float) -> float:
    db, _hop = _frame_rms_db(samples, sample_rate)
    if db.size == 0:
        return 0.0
    active = db[db > max(SILENCE_FLOOR_DBFS, noise_db + 6.0)]
    if active.size == 0:
        return 0.0
    active_db = float(np.percentile(active, 65))
    return float(np.clip(active_db - max(noise_db, SILENCE_FLOOR_DBFS), 0.0, 60.0))


def _speech_ratio(samples: np.ndarray, sample_rate: int, noise_db: float) -> float:
    db, _hop = _frame_rms_db(samples, sample_rate)
    if db.size == 0:
        return 0.0
    threshold = max(DEFAULT_ISOLATION_THR_DB, noise_db + 7.0, SILENCE_FLOOR_DBFS)
    return float(np.mean(db > threshold))


def _score_clip(
    samples: np.ndarray,
    sample_rate: int,
    *,
    noise_db: float,
    start_sec: float,
    end_sec: float,
) -> ReferenceClip:
    dur = float(samples.size) / float(max(1, sample_rate))
    snr = _snr_db(samples, sample_rate, noise_db)
    speech = _speech_ratio(samples, sample_rate, noise_db)
    f0_med, voiced = _f0_stats(samples, sample_rate)
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    clip_ratio = float(np.mean(np.abs(samples) > 0.985)) if samples.size else 0.0

    dur_score = float(np.clip(dur / IDEAL_REFERENCE_CLIP_SEC, 0.0, 1.0))
    snr_score = float(np.clip((snr - 4.0) / 26.0, 0.0, 1.0))
    speech_score = float(np.clip((speech - 0.35) / 0.55, 0.0, 1.0))
    voiced_score = float(np.clip((voiced - 0.15) / 0.60, 0.0, 1.0))
    score = 0.35 * snr_score + 0.25 * voiced_score + 0.20 * speech_score + 0.20 * dur_score
    score -= min(0.50, clip_ratio * 20.0)
    if dur < MIN_REFERENCE_CLIP_SEC:
        score *= 0.25
    if voiced < 0.08:
        score *= 0.35

    return ReferenceClip(
        samples=np.ascontiguousarray(samples, dtype=np.float32),
        sample_rate=int(sample_rate),
        start_sec=round(float(start_sec), 4),
        end_sec=round(float(end_sec), 4),
        score=round(float(max(0.0, score)), 5),
        snr_db=round(float(snr), 2),
        speech_ratio=round(float(speech), 4),
        voiced_ratio=round(float(voiced), 4),
        f0_med_hz=round(float(f0_med), 2),
        peak=round(float(peak), 4),
    )


def _slice(source: np.ndarray, start_sec: float, end_sec: float, sample_rate: int) -> np.ndarray:
    s0 = max(0, int(round(float(start_sec) * sample_rate)))
    s1 = min(source.size, int(round(float(end_sec) * sample_rate)))
    if s1 <= s0:
        return np.zeros(0, dtype=np.float32)
    return np.ascontiguousarray(source[s0:s1], dtype=np.float32)


def _split_long_runs(
    samples: np.ndarray,
    sample_rate: int,
    *,
    max_sec: float,
) -> list[tuple[int, int]]:
    """Split a long speech run at low-energy points; return sample offsets."""
    if samples.size <= int(max_sec * sample_rate):
        return [(0, samples.size)]
    n_chunks = max(2, int(math.ceil(samples.size / float(max_sec * sample_rate))))
    bounds = [0]
    for i in range(1, n_chunks):
        target = int(round(i * samples.size / n_chunks))
        window = int(0.35 * sample_rate)
        a = max(1, target - window)
        b = min(samples.size - 1, target + window)
        if b <= a:
            bounds.append(target)
            continue
        seg = np.abs(samples[a:b])
        # Smooth local energy so the split lands in a pause, not mid-phoneme.
        k = max(1, int(0.010 * sample_rate))
        if seg.size > k:
            seg = np.convolve(seg, np.ones(k, dtype=np.float32) / k, mode="same")
        bounds.append(a + int(np.argmin(seg)))
    bounds.append(samples.size)
    return [
        (bounds[i], bounds[i + 1])
        for i in range(len(bounds) - 1)
        if bounds[i + 1] - bounds[i] > 16
    ]


def _crossfade_concat(
    clips: Sequence[np.ndarray],
    sample_rate: int,
    *,
    fade_sec: float = CROSSFADE_SEC,
) -> np.ndarray:
    usable = [_mono_f32(c) for c in clips if c is not None and c.size > 0]
    if not usable:
        return np.zeros(0, dtype=np.float32)
    if len(usable) == 1:
        return usable[0]
    fade = max(1, int(round(fade_sec * sample_rate)))
    out = usable[0].copy()
    for clip in usable[1:]:
        clip = clip.copy()
        n = min(fade, out.size // 3, clip.size // 3)
        if n < 2:
            out = np.concatenate([out, clip]).astype(np.float32)
            continue
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        tail = out[-n:]
        head = clip[:n]
        out = np.concatenate([out[:-n], tail * ramp[::-1] + head * ramp, clip[n:]]).astype(np.float32)
    return np.ascontiguousarray(out, dtype=np.float32)


def _dedupe_clips(clips: Iterable[ReferenceClip], min_gap_sec: float = 0.20) -> list[ReferenceClip]:
    out: list[ReferenceClip] = []
    for clip in sorted(clips, key=lambda c: (c.start_sec, -c.score)):
        if any(abs(clip.start_sec - prev.start_sec) < min_gap_sec for prev in out):
            continue
        out.append(clip)
    return out


def _speaker_speech_level_db(
    source: np.ndarray,
    utterances: Sequence[Any],
    speaker_id: str,
    sample_rate: int,
) -> float:
    """95th-percentile frame level of this speaker's utterances (dBFS)."""
    levels: list[np.ndarray] = []
    for u in utterances:
        if getattr(u, "speaker_id", None) != speaker_id:
            continue
        start = max(0.0, float(getattr(u, "start_sec", 0.0)) - EDGE_PAD_SEC)
        end = float(getattr(u, "end_sec", 0.0)) + EDGE_PAD_SEC
        if end - start < 0.10:
            continue
        chunk = _slice(source, start, end, sample_rate)
        if chunk.size == 0:
            continue
        db, _hop = _frame_rms_db(chunk, sample_rate)
        if db.size:
            levels.append(db)
    if not levels:
        return SILENCE_FLOOR_DBFS
    return float(np.percentile(np.concatenate(levels), 95.0))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def extract_reference_clips(
    source_samples: np.ndarray,
    utterances: Sequence[Any],
    speaker_id: str,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    noise_floor: np.ndarray | None = None,
    noise_rms_db: float | None = None,
    max_total_sec: float = MAX_REFERENCE_TOTAL_SEC,
    max_clip_sec: float = MAX_REFERENCE_CLIP_SEC,
    min_clip_sec: float = MIN_REFERENCE_CLIP_SEC,
    denoise: bool = True,
    isolation_thr_db: float = DEFAULT_ISOLATION_THR_DB,
) -> list[ReferenceClip]:
    """Extract clean, continuous speech clips for ``speaker_id``.

    The returned clips are already de-noised, high-pass filtered and loudness
    normalised.  They are sorted by source time; use ``score`` to rank them.
    """
    source = _mono_f32(source_samples)
    sr = max(1, int(sample_rate))
    if source.size == 0:
        return []

    noise_db = float(noise_rms_db) if noise_rms_db is not None else estimate_noise_rms_db(source, sr)
    speech_db = _speaker_speech_level_db(source, utterances, speaker_id, sr)
    # Absolute isolation gates are calibrated for normal-level dialogue; relax
    # them to at most 25 dB below this speaker's loud speech so quiet mixes and
    # quiet characters still produce a bank.  A lower (more permissive) manual
    # threshold is still honoured.
    threshold = max(
        SILENCE_FLOOR_DBFS,
        noise_db + 7.0,
        min(float(isolation_thr_db), speech_db - SPEECH_GATE_RANGE_DB),
    )
    min_run_sec = min(MIN_ACTIVE_RUN_SEC, max(0.10, float(min_clip_sec) * 0.5))

    speech_slices: list[tuple[float, float, np.ndarray]] = []
    for u in utterances:
        if getattr(u, "speaker_id", None) != speaker_id:
            continue
        start = max(0.0, float(getattr(u, "start_sec", 0.0)) - EDGE_PAD_SEC)
        end = float(getattr(u, "end_sec", 0.0)) + EDGE_PAD_SEC
        if end - start < 0.10:
            continue
        chunk = _slice(source, start, end, sr)
        if chunk.size == 0:
            continue
        db, hop = _frame_rms_db(chunk, sr)
        runs = _runs_from_mask(
            db > threshold,
            hop / float(sr),
            min_gap_sec=MIN_GAP_SEC,
            min_run_sec=min_run_sec,
        )
        if not runs:
            continue
        for rel_start, rel_end in runs:
            abs_start = start + rel_start - EDGE_PAD_SEC
            abs_end = start + rel_end + EDGE_PAD_SEC
            piece = _slice(source, max(0.0, abs_start), abs_end, sr)
            if piece.size < int(0.12 * sr):
                continue
            for off0, off1 in _split_long_runs(piece, sr, max_sec=max_clip_sec):
                sub = piece[off0:off1]
                if sub.size >= int(min_clip_sec * sr):
                    sub_start = max(0.0, abs_start) + float(off0) / float(sr)
                    sub_end = max(0.0, abs_start) + float(off1) / float(sr)
                    speech_slices.append((sub_start, sub_end, sub))

    if not speech_slices:
        # Nothing passed the gate (very quiet clip, unusual VAD, single breath).
        # Fall back to the speaker's utterance windows so cloning still gets a
        # reference instead of silently degrading to the generic carrier.
        fallback_min = int(min(0.20, float(min_clip_sec)) * sr)
        for u in utterances:
            if getattr(u, "speaker_id", None) != speaker_id:
                continue
            start = max(0.0, float(getattr(u, "start_sec", 0.0)))
            end = float(getattr(u, "end_sec", 0.0))
            piece = _slice(source, start, end, sr)
            if piece.size < fallback_min:
                continue
            for off0, off1 in _split_long_runs(piece, sr, max_sec=max_clip_sec):
                sub = piece[off0:off1]
                if sub.size >= fallback_min:
                    sub_start = start + float(off0) / float(sr)
                    sub_end = start + float(off1) / float(sr)
                    speech_slices.append((sub_start, sub_end, sub))

    clips: list[ReferenceClip] = []
    for start_sec, end_sec, piece in speech_slices:
        y = _highpass(piece, sr)
        if denoise:
            y = _spectral_denoise(y, sr, noise_magnitude=noise_floor)
        y = _fade_edges(y, sr)
        y = _normalize(y)
        if y.size < int(0.20 * sr):
            continue
        clip = _score_clip(y, sr, noise_db=noise_db, start_sec=start_sec, end_sec=end_sec)
        if clip.voiced_ratio < 0.05 and clip.score <= 0.05:
            continue
        clips.append(clip)

    clips = _dedupe_clips(clips)
    if not clips:
        return []

    # Rank by quality, then keep a diverse set until the time budget is met.
    ranked = sorted(clips, key=lambda c: (-c.score, c.start_sec))
    chosen: list[ReferenceClip] = []
    total = 0.0
    for clip in ranked:
        if len(chosen) >= MAX_REFERENCE_CLIPS:
            break
        if total >= max_total_sec:
            break
        if clip.score < 0.10 and chosen:
            continue
        chosen.append(clip)
        total += clip.duration_sec
    if not chosen:
        chosen = ranked[:1]
    return sorted(chosen, key=lambda c: c.start_sec)


def build_reference_bank(
    source_samples: np.ndarray,
    utterances: Sequence[Any],
    speaker_id: str,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    **kwargs: Any,
) -> tuple[np.ndarray, list[ReferenceClip]]:
    """Return ``(pooled_reference, clips)`` for one speaker."""
    clips = extract_reference_clips(
        source_samples, utterances, speaker_id, sample_rate, **kwargs
    )
    if not clips:
        return np.zeros(0, dtype=np.float32), []
    max_total = float(kwargs.get("max_total_sec", MAX_REFERENCE_TOTAL_SEC))
    selected: list[np.ndarray] = []
    total = 0
    for clip in clips:
        if selected and total + clip.samples.size > int(max_total * sample_rate):
            continue
        selected.append(clip.samples)
        total += clip.samples.size
    pooled = _crossfade_concat(selected, sample_rate)
    return _normalize(pooled), clips


def isolate_speaker_reference(
    source_samples: np.ndarray,
    utterances: Sequence[Any],
    speaker_id: str,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    noise_floor: np.ndarray | None = None,
    **kwargs: Any,
) -> np.ndarray:
    """Backwards-compatible single pooled reference for ``speaker_id``."""
    pooled, _clips = build_reference_bank(
        source_samples,
        utterances,
        speaker_id,
        sample_rate,
        noise_floor=noise_floor,
        **kwargs,
    )
    return pooled


def _safe_component(value: Any) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(value))


def _manifest_path(voices_dir: Path, slug: str, speaker_id: str) -> Path:
    return Path(voices_dir) / f"{_safe_component(slug)}_{_safe_component(speaker_id)}{_MANIFEST_SUFFIX}"


def _file_fingerprint(paths: Sequence[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        try:
            st = Path(p).stat()
            h.update(str(Path(p).name).encode("utf-8"))
            h.update(str(st.st_size).encode("utf-8"))
            h.update(str(int(st.st_mtime_ns)).encode("utf-8"))
        except OSError:
            continue
    return h.hexdigest()[:16]


def save_reference_bank(
    voices_dir: Path,
    slug: str,
    speaker_id: str,
    clips: Sequence[ReferenceClip],
    pooled: np.ndarray,
    sample_rate: int,
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist individual clips + pooled reference + manifest.

    The pooled ``*_reference.wav`` keeps older callers working; the manifest is
    the authoritative source for multi-clip clones.
    """
    import soundfile as sf

    voices_dir = Path(voices_dir)
    voices_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{_safe_component(slug)}_{_safe_component(speaker_id)}"

    clip_paths: list[str] = []
    clip_meta: list[dict[str, Any]] = []
    for i, clip in enumerate(clips):
        rel = f"{stem}_ref{i + 1:02d}.wav"
        path = voices_dir / rel
        tmp = voices_dir / f".{path.stem}.{os.getpid()}.tmp.wav"
        sf.write(str(tmp), _normalize(clip.samples), int(sample_rate), subtype="PCM_16")
        os.replace(tmp, path)
        clip_paths.append(str(path))
        meta = clip.to_dict()
        meta["path"] = str(path)
        clip_meta.append(meta)

    pooled_path: Path | None = None
    if pooled is not None and pooled.size > 0:
        pooled_path = voices_dir / f"{stem}_reference.wav"
        tmp = voices_dir / f".{pooled_path.stem}.{os.getpid()}.tmp.wav"
        sf.write(str(tmp), _normalize(pooled), int(sample_rate), subtype="PCM_16")
        os.replace(tmp, pooled_path)

    manifest: dict[str, Any] = {
        "algo": REFERENCE_ALGO_VERSION,
        "speaker_id": speaker_id,
        "slug": slug,
        "sample_rate": int(sample_rate),
        "pooled_reference": str(pooled_path) if pooled_path is not None else "",
        "clips": clip_paths,
        "clip_meta": clip_meta,
        "total_duration_sec": round(
            float(sum(c.samples.size for c in clips)) / float(max(1, sample_rate)), 4
        ),
        "fingerprint": _file_fingerprint(
            [Path(p) for p in clip_paths] + ([pooled_path] if pooled_path else [])
        ),
    }
    if extra:
        manifest.update({k: v for k, v in extra.items() if k not in manifest})
    path = _manifest_path(voices_dir, slug, speaker_id)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with _MANIFEST_LOCK:
        tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    return manifest


def load_reference_manifest(voices_dir: Path, speaker_id: str) -> dict[str, Any] | None:
    """Find and load a speaker's reference manifest (if one was written)."""
    if voices_dir is None:
        return None
    pattern = f"*_{_safe_component(speaker_id)}{_MANIFEST_SUFFIX}"
    try:
        matches = sorted(Path(voices_dir).glob(pattern))
    except OSError:
        return None
    for path in matches:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict):
            return data
    return None


def find_reference_clips(voices_dir: Path | None, speaker_id: str) -> list[Path]:
    """Return the best available reference clips for ``speaker_id``.

    Preference order: manifest clips -> individual ``*_refNN.wav`` files ->
    pooled ``*_reference.wav``.  Paths that disappeared from disk are ignored.
    """
    if voices_dir is None:
        return []
    voices_dir = Path(voices_dir)
    manifest = load_reference_manifest(voices_dir, speaker_id)
    if manifest:
        paths = [Path(p) for p in manifest.get("clips") or [] if p]
        existing = [p for p in paths if p.is_file() and p.stat().st_size > 0]
        if existing:
            return existing
        pooled = manifest.get("pooled_reference")
        if pooled and Path(pooled).is_file() and Path(pooled).stat().st_size > 0:
            return [Path(pooled)]

    safe_id = _safe_component(speaker_id)
    try:
        individual = sorted(voices_dir.glob(f"*_{safe_id}_ref[0-9][0-9].wav"))
    except OSError:
        individual = []
    existing = [p for p in individual if p.is_file() and p.stat().st_size > 0]
    if existing:
        return existing

    try:
        pooled = sorted(voices_dir.glob(f"*_{safe_id}_reference.wav"))
    except OSError:
        pooled = []
    for path in pooled:
        try:
            if path.is_file() and path.stat().st_size > 0:
                return [path]
        except OSError:
            continue
    return []
