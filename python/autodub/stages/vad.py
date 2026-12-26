"""Stage 1: Voice Activity Detection (Silero VAD v5 ONNX) and C++ GapMap construction."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from autodub import cpp
from autodub.core.config import AutoDubConfig
from autodub.core.contracts import DubProject, SilenceContext, Utterance
from autodub.models.loader import ModelResidencyManager
from autodub.models.onnx_models import make_session, resolve_model

_LOG = logging.getLogger(__name__)

_SILERO_MODEL = ("silero_vad", "silero_vad.onnx", "silero_vad_v5.onnx")
_SILERO_SR = 16000
_SILERO_WINDOW = 512


def _resample_to_16k(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate == _SILERO_SR:
        return np.asarray(samples, dtype=np.float32)
    try:
        from scipy.signal import resample_poly

        g = np.gcd(int(sample_rate), _SILERO_SR)
        return np.asarray(
            resample_poly(samples, _SILERO_SR // g, int(sample_rate) // g), dtype=np.float32
        )
    except Exception:
        n_out = int(round(len(samples) * _SILERO_SR / float(sample_rate)))
        return np.interp(
            np.linspace(0, len(samples) - 1, n_out), np.arange(len(samples)), samples
        ).astype(np.float32)


def _speech_runs_from_probs(
    probs: np.ndarray,
    frame_sec: float,
    threshold: float,
    min_speech_ms: float,
    min_silence_ms: float,
    speech_pad_ms: float,
) -> list[tuple[float, float]]:
    active = probs >= float(threshold)
    n = active.size
    min_sil = max(1, int(round(min_silence_ms / (frame_sec * 1000.0))))
    min_sp = max(1, int(round(min_speech_ms / (frame_sec * 1000.0))))
    pad = int(round(speech_pad_ms / (frame_sec * 1000.0)))

    i = 0
    while i < n:  # close short pauses
        if not active[i]:
            j = i
            while j < n and not active[j]:
                j += 1
            if i > 0 and j < n and (j - i) < min_sil:
                active[i:j] = True
            i = j
        else:
            i += 1

    runs: list[tuple[float, float]] = []
    i = 0
    while i < n:
        if active[i]:
            j = i
            while j < n and active[j]:
                j += 1
            if (j - i) >= min_sp:
                runs.append((max(0, i - pad) * frame_sec, min(n, j + pad) * frame_sec))
            i = j
        else:
            i += 1
    return runs


def _silero_vad_segments(
    samples: np.ndarray,
    sample_rate: int,
    threshold: float,
    min_speech_ms: float,
    min_silence_ms: float,
    speech_pad_ms: float,
) -> list[tuple[float, float]] | None:
    """Frame-level Silero VAD on CPU; None when the ONNX model is not installed."""
    path = resolve_model(*_SILERO_MODEL)
    if path is None:
        return None
    try:
        sess = make_session(path)
        wav16 = _resample_to_16k(samples, sample_rate)
        state = np.zeros((2, 1, 128), dtype=np.float32)
        sr_tensor = np.array(_SILERO_SR, dtype=np.int64)
        probs: list[float] = []
        n_chunks = len(wav16) // _SILERO_WINDOW
        for idx in range(n_chunks):
            chunk = wav16[idx * _SILERO_WINDOW : (idx + 1) * _SILERO_WINDOW][None, :]
            out, state = sess.run(None, {"input": chunk, "state": state, "sr": sr_tensor})
            probs.append(float(np.asarray(out).reshape(-1)[0]))
        if not probs:
            return []
        frame_sec = _SILERO_WINDOW / float(_SILERO_SR)
        return _speech_runs_from_probs(
            np.asarray(probs, dtype=np.float32),
            frame_sec,
            threshold,
            min_speech_ms,
            min_silence_ms,
            speech_pad_ms,
        )
    except Exception:
        _LOG.warning("Silero VAD ONNX failed; falling back to energy VAD", exc_info=True)
        return None


def _energy_vad_segments(
    samples: np.ndarray,
    sample_rate: int,
    min_speech_ms: float = 250.0,
    min_silence_ms: float = 120.0,
    speech_pad_ms: float = 30.0,
    threshold_db: float = -38.0,
) -> list[tuple[float, float]]:
    """Detect speech intervals from frame RMS hysteresis (fallback when no VAD model)."""
    frame_ms = 10.0
    hop = int(sample_rate * frame_ms / 1000.0)
    n_frames = len(samples) // hop
    if n_frames == 0:
        return []
    reshaped = samples[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(reshaped * reshaped, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)
    probs = (db > threshold_db).astype(np.float32)
    return _speech_runs_from_probs(
        probs, frame_ms / 1000.0, 0.5, min_speech_ms, min_silence_ms, speech_pad_ms
    )


def run_vad(
    project: DubProject,
    audio_samples: np.ndarray,
    config: AutoDubConfig,
) -> tuple[DubProject, cpp.GapMap]:
    """Detect speech intervals and build C++ GapMap for silence borrowing."""
    ModelResidencyManager.instance().acquire("silero-vad-v5", compute_type="onnx_cpu")

    sr = int(project.media.sample_rate or 48000)
    dur = float(project.media.duration_sec or (len(audio_samples) / float(sr)))

    engine = str(config.get("vad", "engine", "silero-onnx")).lower()
    threshold = float(config.get("vad", "threshold", 0.45))
    min_speech_ms = float(config.get("vad", "min_speech_duration_ms", 250.0))
    min_silence_ms = float(config.get("vad", "min_silence_duration_ms", 120.0))
    speech_pad_ms = float(config.get("vad", "speech_pad_ms", 30.0))
    borrow_min_gap_ms = float(config.get("vad", "borrowable_min_gap_ms", 120.0))
    borrow_max_ratio = float(config.get("vad", "borrowable_max_ratio", 0.40))

    cues_path = Path(project.media.path).with_suffix(".cues.json")
    segments: list[tuple[float, float]] = []
    cue_metadata: list[dict] = []
    if cues_path.exists():
        with open(cues_path, "r", encoding="utf-8") as f:
            cues_data = json.load(f)
        for item in cues_data.get("utterances", []):
            segments.append((float(item["start_sec"]), float(item["end_sec"])))
            cue_metadata.append(item)

    if not segments and engine in ("silero-onnx", "silero", "onnx"):
        sil = _silero_vad_segments(
            audio_samples, sr, threshold, min_speech_ms, min_silence_ms, speech_pad_ms
        )
        if sil:
            segments = sil

    if not segments:
        segments = _energy_vad_segments(
            audio_samples,
            sr,
            min_speech_ms=min_speech_ms,
            min_silence_ms=min_silence_ms,
            speech_pad_ms=speech_pad_ms,
        )

    if not segments and dur > 0.5:
        segments = [(0.2, min(dur - 0.2, 2.5))]

    speech_ivs: list[cpp.SpeechInterval] = []
    for idx, (s_sec, e_sec) in enumerate(segments):
        u_id = (
            cue_metadata[idx].get("utt_id", f"utt_{idx + 1:03d}")
            if idx < len(cue_metadata)
            else f"utt_{idx + 1:03d}"
        )
        speech_ivs.append(cpp.SpeechInterval(u_id, float(s_sec), float(e_sec)))

    gap_map = cpp.GapMap(speech_ivs, dur, borrow_min_gap_ms, borrow_max_ratio)

    del project.utterances[:]
    for idx, (s_sec, e_sec) in enumerate(segments):
        ctx = gap_map.context_for_utterance(idx)
        lead_ms, trail_ms, borrow_ms = ctx.lead_gap_ms, ctx.trail_gap_ms, ctx.borrowable_ms
        utt_id = f"utt_{idx + 1:03d}"
        spk_id = ""
        text_src = ""
        if idx < len(cue_metadata):
            utt_id = cue_metadata[idx].get("utt_id", utt_id)
            spk_id = cue_metadata[idx].get("speaker_id", "")
            text_src = cue_metadata[idx].get("text_src", "")

        project.utterances.append(
            Utterance(
                utt_id=utt_id,
                speaker_id=spk_id,
                start_sec=round(s_sec, 4),
                end_sec=round(e_sec, 4),
                text_src=text_src,
                gap=SilenceContext(
                    lead_gap_ms=round(float(lead_ms), 2),
                    trail_gap_ms=round(float(trail_ms), 2),
                    borrowable_ms=round(float(borrow_ms), 2),
                ),
            )
        )

    return project, gap_map
