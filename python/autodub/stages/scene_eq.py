"""SceneEQ (M7): put the clone in the same room as the scene.

1. Match the dub's long-term 1/3-octave spectrum to the source dialogue stem
   with a bounded (+/-3 dB) FIR.
2. Estimate room decay from gap energy tails and add an optional short reverb
   send (<= 64 ms) so the voice is not a dry studio booth.
"""

from __future__ import annotations

from typing import Any

import numpy as np

N_FFT = 4096
HOP = 2048
MAX_EQ_DB = 3.0
MAX_REVERB_MS = 64.0


def third_octave_band_edges(sample_rate: int, n_fft: int = N_FFT) -> list[tuple[int, int]]:
    """FFT bin ranges for 1/3-octave bands from 100 Hz to Nyquist-safe 12 kHz."""
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    edges: list[tuple[int, int]] = []
    center = 100.0
    while center < min(12000.0, sample_rate / 2.0 - 200.0):
        lo = center / (2.0 ** (1.0 / 6.0))
        hi = center * (2.0 ** (1.0 / 6.0))
        idx = np.where((freqs >= lo) & (freqs < hi))[0]
        if idx.size:
            edges.append((int(idx[0]), int(idx[-1]) + 1))
        center *= 2.0 ** (1.0 / 3.0)
    return edges


def band_energies(audio: np.ndarray, sample_rate: int, n_fft: int = N_FFT) -> np.ndarray:
    """Average power per 1/3-octave band over frames (dB re 1.0)."""
    x = np.asarray(audio, dtype=np.float32)
    edges = third_octave_band_edges(sample_rate, n_fft)
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size))
    window = np.hanning(n_fft).astype(np.float32)
    acc = np.zeros(len(edges), dtype=np.float64)
    count = 0
    for start in range(0, x.size - n_fft + 1, HOP):
        spec = np.abs(np.fft.rfft(x[start : start + n_fft] * window)) ** 2
        for i, (lo, hi) in enumerate(edges):
            acc[i] += float(np.mean(spec[lo:hi]))
        count += 1
    acc /= max(1, count)
    return 10.0 * np.log10(acc + 1e-12)


def match_eq(
    dub: np.ndarray,
    source_dialogue: np.ndarray,
    sample_rate: int,
    max_db: float = MAX_EQ_DB,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a bounded spectral match; returns (equalized dub, per-band gain dB)."""
    x = np.asarray(dub, dtype=np.float32)
    if x.size == 0:
        return x, np.zeros(0)
    src_db = band_energies(source_dialogue, sample_rate)
    dub_db = band_energies(x, sample_rate)
    gains_db = np.clip(src_db - dub_db, -max_db, max_db)
    edges = third_octave_band_edges(sample_rate)
    freqs = np.fft.rfftfreq(N_FFT, d=1.0 / sample_rate)
    centers = np.asarray([0.5 * (freqs[lo] + freqs[hi - 1]) for lo, hi in edges], dtype=np.float64)
    if centers.size == 0:
        return x, gains_db
    curve_db = np.interp(freqs, centers, gains_db, left=float(gains_db[0]), right=0.0)
    curve = (10.0 ** (curve_db / 20.0)).astype(np.float32)

    window = np.hanning(N_FFT).astype(np.float32)
    out = np.zeros(x.size + N_FFT, dtype=np.float32)
    norm = np.zeros(x.size + N_FFT, dtype=np.float32)
    for start in range(0, max(1, x.size), HOP):
        frame = x[start : start + N_FFT]
        if frame.size < N_FFT:
            frame = np.pad(frame, (0, N_FFT - frame.size))
        spec = np.fft.rfft(frame * window) * curve
        y = np.fft.irfft(spec, n=N_FFT).astype(np.float32) * window
        out[start : start + N_FFT] += y
        norm[start : start + N_FFT] += window * window
    out = out[: x.size] / np.maximum(1e-6, norm[: x.size])
    return np.ascontiguousarray(out, dtype=np.float32), gains_db


def estimate_room_decay(
    source: np.ndarray,
    utterances: list[Any],
    sample_rate: int,
) -> float:
    """Median T60 (seconds) from energy decay in inter-utterance gaps."""
    x = np.asarray(source, dtype=np.float32)
    decays: list[float] = []
    ordered = sorted(utterances, key=lambda u: float(u.start_sec))
    for prev, nxt in zip(ordered, ordered[1:]):
        gap_start = int(round(float(prev.end_sec) * sample_rate))
        gap_end = int(round(float(nxt.start_sec) * sample_rate))
        if gap_end - gap_start < int(0.08 * sample_rate):
            continue
        tail_start = max(int(round(float(prev.end_sec - 0.12) * sample_rate)), 0)
        tail_end = min(gap_end, int(round(float(prev.end_sec) * sample_rate)) + int(0.25 * sample_rate))
        tail = x[tail_start:tail_end]
        if tail.size < 256:
            continue
        hop = max(1, int(0.01 * sample_rate))
        n = tail.size // hop
        rms = np.sqrt(np.mean(tail[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
        db = 20.0 * np.log10(rms)
        peak = int(np.argmax(db))
        seg = db[peak:][db[peak:] > db.max() - 30.0]
        if seg.size < 4:
            continue
        t = np.arange(seg.size) * 0.01
        slope = float(np.polyfit(t, seg, 1)[0])  # dB/s
        if slope < -1.0:
            decays.append(float(np.clip(-60.0 / slope, 0.10, 1.20)))
    return float(np.median(decays)) if decays else 0.18


def add_room_send(
    dub: np.ndarray,
    t60_sec: float,
    sample_rate: int,
    wet: float = 0.08,
) -> np.ndarray:
    """Short synthetic room send so the voice sits in the scene, not a booth."""
    x = np.asarray(dub, dtype=np.float32)
    if x.size == 0 or wet <= 0.0:
        return x
    ir_len = int(min(MAX_REVERB_MS, max(12.0, t60_sec * 1000.0 * 0.3)) * sample_rate / 1000.0)
    ir_len = max(8, ir_len)
    t = np.arange(ir_len, dtype=np.float32) / float(sample_rate)
    decay = np.exp(-6.9078 * t / max(1e-3, t60_sec * 0.3))
    rng = np.random.default_rng(1234)
    ir = (rng.standard_normal(ir_len).astype(np.float32) * decay)
    ir[0] = 1.0
    ir /= float(np.sqrt(np.sum(ir * ir)) + 1e-8)
    wet_sig = np.convolve(x, ir, mode="same").astype(np.float32)
    return np.ascontiguousarray((1.0 - wet) * x + wet * wet_sig, dtype=np.float32)
