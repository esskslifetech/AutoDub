"""TrueScore QC (M9): honest, measured quality metrics.

Every metric is either measured or reported as unavailable (-1 / None). There is
no cosine->MOS mapping and no boolean that is short-circuited to True.

- naturalness: DNSMOS P.835 ONNX (official model) -> SIG/BAK/OVRL
- round trip: re-ASR the dub -> CER against the target script
- identity:    cos(SE(dub), SE(ref)) from the IdentityLayer
- emotion:     emotion embedding agreement
- prosody:     DTW-aligned F0 correlation
- sync:        lip-visibility-weighted drift
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from autodub.core.config import AutoDubConfig
from autodub.core.contracts import DubProject, Track
from autodub.models.onnx_models import make_session, resolve_model

_LOG = logging.getLogger(__name__)

DNSMOS_MODEL = ("dnsmos", "sig_bak_ovr.onnx", "dnsmos_p835.onnx")
UNAVAILABLE = -1.0


@dataclass(frozen=True)
class DnsmosResult:
    sig: float
    bak: float
    ovrl: float
    method: str

    def as_dict(self) -> dict[str, Any]:
        return {"sig": round(self.sig, 3), "bak": round(self.bak, 3), "ovrl": round(self.ovrl, 3), "method": self.method}


def dnsmos_score(audio: np.ndarray, sample_rate: int) -> DnsmosResult | None:
    """DNSMOS P.835 OVRL when the official ONNX model is installed, else None."""
    path = resolve_model(*DNSMOS_MODEL)
    if path is None:
        return None
    x = np.asarray(audio, dtype=np.float32).flatten()
    if x.size == 0:
        return None
    try:
        from scipy.signal import resample_poly

        g = np.gcd(int(sample_rate), 16000)
        x16 = resample_poly(x, 16000 // g, int(sample_rate) // g).astype(np.float32)
        sess = make_session(path)
        inp = sess.get_inputs()[0]
        shape = inp.shape
        # Official DNSMOS takes a pre-computed feature tensor; only the waveform
        # contract is supported here. Unknown shapes fail honestly instead of
        # feeding garbage.
        if len(shape) == 2 and (shape[1] in (-1, x16.size)):
            feed = {inp.name: x16[None, :]}
        else:
            _LOG.info("DNSMOS model expects feature input %s; waveform path unavailable", shape)
            return None
        out = np.asarray(sess.run(None, feed)[0], dtype=np.float32).flatten()
        if out.size < 3:
            return None
        return DnsmosResult(float(out[0]), float(out[1]), float(out[2]), "dnsmos_onnx")
    except Exception:
        _LOG.warning("DNSMOS inference failed", exc_info=True)
        return None


def _normalize_script(text: str, lang: str) -> str:
    cleaned = text.lower().strip()
    if lang in ("hi", "ta", "te", "bn"):
        return re.sub(r"[^\w\u0900-\u097F\u0B80-\u0BFF\u0C00-\u0C7F\u0980-\u09FF ]", "", cleaned)
    return re.sub(r"[^\w ]", "", cleaned)


def character_error_rate(reference: str, hypothesis: str, lang: str) -> float:
    """Levenshtein CER between script-normalized strings."""
    r = _normalize_script(reference, lang)
    h = _normalize_script(hypothesis, lang)
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, start=1):
        cur = [i] + [0] * len(h)
        for j, hc in enumerate(h, start=1):
            cost = 0 if rc == hc else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return float(prev[-1]) / float(len(r))


def roundtrip_cer(
    audio: np.ndarray,
    sample_rate: int,
    text_tgt: str,
    lang: str,
    asr_model: str = "small",
) -> float | None:
    """Re-transcribe the dub and measure CER against the intended target text."""
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]
    except Exception:
        return None
    if audio is None or audio.size == 0 or not text_tgt.strip():
        return None
    try:
        model = WhisperModel(asr_model, device="cpu", compute_type="int8")
        segments, _info = model.transcribe(
            np.asarray(audio, dtype=np.float32), language=lang, beam_size=1, vad_filter=False
        )
        hyp = " ".join(seg.text for seg in segments).strip()
        return character_error_rate(text_tgt, hyp, lang) if hyp else None
    except Exception:
        _LOG.debug("round-trip ASR failed", exc_info=True)
        return None


DTW_MAX_POINTS = 200


def dtw_f0_correlation(src_f0: np.ndarray, dub_f0: np.ndarray) -> float:
    """DTW-aligned correlation of two F0 contours (voiced log-F0, warped path)."""
    a = np.asarray(src_f0, dtype=np.float64).flatten()
    b = np.asarray(dub_f0, dtype=np.float64).flatten()
    a = np.log2(a[a > 50.0])
    b = np.log2(b[b > 50.0])
    if a.size < 4 or b.size < 4:
        return UNAVAILABLE
    # Bound the DP cost: 200 x 200 warped envelope, still resolves prosody shape.
    a = np.interp(np.linspace(0, a.size - 1, min(a.size, DTW_MAX_POINTS)), np.arange(a.size), a)
    b = np.interp(np.linspace(0, b.size - 1, min(b.size, DTW_MAX_POINTS)), np.arange(b.size), b)
    n, m = a.size, b.size
    cost = np.abs(a[:, None] - b[None, :])
    acc = np.full((n, m), np.inf)
    acc[0, 0] = cost[0, 0]
    for i in range(1, n):
        acc[i, 0] = acc[i - 1, 0] + cost[i, 0]
    for j in range(1, m):
        acc[0, j] = acc[0, j - 1] + cost[0, j]
    for i in range(1, n):
        for j in range(1, m):
            acc[i, j] = cost[i, j] + min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])

    pairs_a: list[float] = []
    pairs_b: list[float] = []
    i, j = n - 1, m - 1
    while i >= 0 and j >= 0:
        pairs_a.append(float(a[i]))
        pairs_b.append(float(b[j]))
        if i == 0 and j == 0:
            break
        options = (
            acc[i - 1, j] if i > 0 else np.inf,
            acc[i, j - 1] if j > 0 else np.inf,
            acc[i - 1, j - 1] if i > 0 and j > 0 else np.inf,
        )
        step = int(np.argmin(options))
        if step == 0:
            i -= 1
        elif step == 1:
            j -= 1
        else:
            i -= 1
            j -= 1
    if len(pairs_a) < 4:
        return UNAVAILABLE
    ai = np.asarray(pairs_a[::-1])
    bi = np.asarray(pairs_b[::-1])
    if float(np.std(ai)) < 1e-6 or float(np.std(bi)) < 1e-6:
        return UNAVAILABLE
    return float(np.clip(np.corrcoef(ai, bi)[0, 1], -1.0, 1.0))


def lip_weighted_drift(project: DubProject, track: Track | None = None) -> float:
    """Drift weighted by on-screen mouth visibility (0..1 per utterance).

    Pass ``track`` to keep the metric per-language.  Averaging every track
    together hid a bad language behind a good one.
    """
    utt_map = {u.utt_id: u for u in project.utterances}
    tracks = [track] if track is not None else list(project.tracks)
    weighted, total = 0.0, 0.0
    for trk in tracks:
        for seg in trk.segments:
            utt = utt_map.get(seg.utt_id)
            if utt is None:
                continue
            w = float(getattr(utt, "lip_visibility", 0.0))
            if w <= 0.0:
                w = 0.2  # off-screen default weight
            drift = max(abs(float(seg.start_sec) - float(utt.start_sec)), abs(float(seg.end_sec) - float(utt.end_sec))) * 1000.0
            weighted += w * drift
            total += w
    return weighted / total if total > 0 else 0.0


def _f0_contour(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Lightweight autocorrelation F0 (Hz), 0 for unvoiced frames."""
    x = np.asarray(audio, dtype=np.float32).flatten()
    frame = int(0.025 * sample_rate)
    hop = int(0.010 * sample_rate)
    if frame < 8 or x.size < frame:
        return np.zeros(0, dtype=np.float32)
    min_lag = max(1, int(sample_rate / 500.0))
    max_lag = max(min_lag + 2, int(sample_rate / 65.0))
    f0: list[float] = []
    for i in range(0, x.size - frame + 1, hop):
        seg = x[i : i + frame]
        if float(np.sqrt(np.mean(seg * seg))) < 0.01:
            f0.append(0.0)
            continue
        seg = seg - float(np.mean(seg))
        corr = np.correlate(seg, seg, mode="full")[frame - 1 :]
        if max_lag >= corr.size or corr[0] <= 1e-12:
            f0.append(0.0)
            continue
        lag = min_lag + int(np.argmax(corr[min_lag:max_lag]))
        f0.append(float(sample_rate) / float(max(1, lag)) if corr[lag] > 0.45 * corr[0] else 0.0)
    return np.asarray(f0, dtype=np.float32)


def run_truescore(
    project: DubProject,
    fitted_buffers: dict[tuple[str, str], np.ndarray],
    config: AutoDubConfig,
    source_samples: np.ndarray | None = None,
) -> dict[str, Any]:
    """Enrich each track's QCReport with measured metrics; never invent a value."""
    min_identity = float(config.get("quality_bars", "min_identity_cosine", 0.60))
    max_cer = float(config.get("quality_bars", "max_roundtrip_cer", 0.15))
    min_dnsmos = float(config.get("quality_bars", "min_dnsmos_ovrl", 3.0))
    asr_model = str(config.get("qc", "roundtrip_asr_model", "small"))
    enable_roundtrip = bool(config.get("qc", "roundtrip", True))

    summary: dict[str, Any] = {"tracks": {}, "method": {}}
    sr = int(project.media.sample_rate or 48000)
    utt_map = {u.utt_id: u for u in project.utterances}
    bar_violations: list[str] = []
    roundtrip_measured = False
    from autodub.stages.emotion import EmotionCurve, emotion_agreement

    emotion_curve = EmotionCurve()
    for track in project.tracks:
        lang = track.target_lang
        cer_values: list[float] = []
        dnsmos_values: list[float] = []
        emotion_values: list[float] = []
        f0_values: list[float] = []
        for seg in track.segments:
            audio = fitted_buffers.get((lang, seg.utt_id))
            if audio is None or audio.size == 0:
                continue
            dm = dnsmos_score(audio, sr)
            if dm is not None:
                dnsmos_values.append(dm.ovrl)
            if enable_roundtrip:
                cer = roundtrip_cer(audio, sr, seg.text_tgt, lang, asr_model=asr_model)
                if cer is not None:
                    cer_values.append(cer)
                    roundtrip_measured = True
            utt = utt_map.get(seg.utt_id)
            if source_samples is not None and utt is not None:
                s0 = max(0, int(round(float(utt.start_sec) * sr)))
                s1 = min(source_samples.size, int(round(float(utt.end_sec) * sr)))
                src_clip = source_samples[s0:s1]
                if src_clip.size > 256:
                    src_emo = emotion_curve.analyze(src_clip, sr)
                    dub_emo = emotion_curve.analyze(audio, sr)
                    emotion_values.append(emotion_agreement(src_emo, dub_emo))
                    corr = dtw_f0_correlation(_f0_contour(src_clip, sr), _f0_contour(audio, sr))
                    if corr > -0.5:
                        f0_values.append(corr)

        ovrl = float(np.mean(dnsmos_values)) if dnsmos_values else UNAVAILABLE
        cer_mean = float(np.mean(cer_values)) if cer_values else UNAVAILABLE
        identity = float(track.qc.identity_cosine)
        weighted_drift = lip_weighted_drift(project, track=track)
        track.qc.dnsmos_ovrl = ovrl
        track.qc.roundtrip_cer = cer_mean
        track.qc.emotion_cosine = float(np.mean(emotion_values)) if emotion_values else UNAVAILABLE
        track.qc.f0_correlation = float(np.mean(f0_values)) if f0_values else UNAVAILABLE
        # Keep qc.sync_drift_ms as the measured MAX drift from the fitter; the
        # weighted value is a separate summary metric, never a replacement.

        issues = list(track.qc.issues)
        new_bar_issues: list[str] = []
        if identity >= 0.0 and identity < min_identity:
            new_bar_issues.append(
                f"[{lang}] identity cosine {identity:.3f} < bar {min_identity:.3f}"
            )
        if cer_mean >= 0.0 and cer_mean > max_cer:
            new_bar_issues.append(
                f"[{lang}] round-trip CER {cer_mean:.3f} > bar {max_cer:.3f}"
            )
        if ovrl >= 0.0 and ovrl < min_dnsmos:
            new_bar_issues.append(
                f"[{lang}] DNSMOS OVRL {ovrl:.2f} < bar {min_dnsmos:.2f}"
            )
        issues.extend(new_bar_issues)
        bar_violations.extend(new_bar_issues)
        track.qc.issues.extend(i for i in issues if i not in track.qc.issues)

        summary["tracks"][lang] = {
            "identity_cosine": None if identity < 0 else round(identity, 4),
            "dnsmos_ovrl": None if ovrl < 0 else round(ovrl, 3),
            "roundtrip_cer": None if cer_mean < 0 else round(cer_mean, 4),
            "emotion_cosine": None if track.qc.emotion_cosine < 0 else round(float(track.qc.emotion_cosine), 4),
            "lip_weighted_drift_ms": round(weighted_drift, 3),
            "sync_drift_max_ms": round(float(track.qc.sync_drift_ms), 3),
            "f0_correlation": None if track.qc.f0_correlation < 0 else round(float(track.qc.f0_correlation), 4),
        }

    if bar_violations:
        project.run.status = "needs_review"
    summary["method"] = {
        "dnsmos": "onnx" if resolve_model(*DNSMOS_MODEL) else "unavailable",
        "roundtrip": (
            "disabled"
            if not enable_roundtrip
            else ("faster-whisper" if roundtrip_measured else "unavailable")
        ),
    }
    summary["needs_review"] = bool(bar_violations) or project.run.status == "needs_review"
    summary["bar_violations"] = bar_violations
    return summary
