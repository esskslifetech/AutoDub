"""Stem separation (M7): MDX-Net ONNX inside speech windows, band-split fast path.

MDX runs only inside speech windows + 200 ms margins (cuts CPU 60-80%); the
cheap band split fills the rest. Preview profile keeps the band split as its
"fast stems" engine.
"""

from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from autodub.models.onnx_models import resolve_model
from autodub.models.loader import ModelResidencyManager

_LOG = logging.getLogger(__name__)

SPEECH_MARGIN_SEC = 0.20
MDX_MODEL = ("mdx_net", "UVR-MDX-NET-Inst_HQ_3.onnx", "model.onnx")


@dataclass
class StemPair:
    background: np.ndarray
    vocal: np.ndarray
    engine: str = "band-split"
    regions_processed: int = field(default=0)


def _merged_speech_regions(utterances: list[Any], duration_sec: float) -> list[tuple[float, float]]:
    spans = sorted(
        (max(0.0, float(u.start_sec) - SPEECH_MARGIN_SEC), min(duration_sec, float(u.end_sec) + SPEECH_MARGIN_SEC))
        for u in utterances
    )
    out: list[tuple[float, float]] = []
    for s, e in spans:
        if out and s <= out[-1][1] + 0.05:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def band_split_stems(
    source_samples: np.ndarray,
    utterances: list[Any],
    sample_rate: int = 48000,
    preserve_mask: np.ndarray | None = None,
) -> StemPair:
    """Cheap vocal-band suppression used as preview stems and as the MDX filler."""
    n = source_samples.size
    if n < 1024:
        return StemPair(source_samples.copy(), np.zeros_like(source_samples), "band-split")

    sos_low = butter(2, 155.0 / (0.5 * float(sample_rate)), btype="lowpass", output="sos")
    sos_speech = butter(
        2,
        [155.0 / (0.5 * float(sample_rate)), 5400.0 / (0.5 * float(sample_rate))],
        btype="bandpass",
        output="sos",
    )
    sos_high = butter(2, 5400.0 / (0.5 * float(sample_rate)), btype="highpass", output="sos")

    low_amb = sosfilt(sos_low, source_samples).astype(np.float32)
    speech_band = sosfilt(sos_speech, source_samples).astype(np.float32)
    high_air = sosfilt(sos_high, source_samples).astype(np.float32)

    vocal_gain = np.ones(n, dtype=np.float32)
    fade_len = int(0.045 * sample_rate)
    pad_len = int(0.035 * sample_rate)
    for utt in utterances:
        s0 = max(0, int(round(utt.start_sec * sample_rate)) - pad_len)
        s1 = min(n, int(round(utt.end_sec * sample_rate)) + pad_len)
        if s1 <= s0:
            continue
        vocal_gain[s0:s1] = 0.015
        f_in = min(fade_len, (s1 - s0) // 3)
        if f_in > 1:
            ramp = np.linspace(1.0, 0.015, f_in, dtype=np.float32)
            vocal_gain[s0 : s0 + f_in] = np.minimum(vocal_gain[s0 : s0 + f_in], ramp)
            vocal_gain[s1 - f_in : s1] = np.minimum(vocal_gain[s1 - f_in : s1], ramp[::-1])

    win = max(1, int(0.025 * sample_rate))
    sp_env = np.sqrt(
        np.convolve(speech_band * speech_band, np.ones(win, dtype=np.float32) / win, mode="same") + 1e-12
    )
    auto_gate = np.where(sp_env > 0.018, 0.018 / (sp_env + 1e-9), 1.0).astype(np.float32)
    vocal_gain = np.minimum(vocal_gain, auto_gate)

    if preserve_mask is not None and preserve_mask.size == n:
        # NonVerbalKeep: never suppress the original performance in preserved regions.
        vocal_gain[preserve_mask] = 1.0

    bg = (0.72 * low_amb + speech_band * vocal_gain + 0.55 * high_air).astype(np.float32)
    vocal = (source_samples - bg).astype(np.float32)
    return StemPair(np.ascontiguousarray(bg), np.ascontiguousarray(vocal), "band-split")


def mdx_available() -> bool:
    try:
        import audio_separator  # noqa: F401
    except Exception:
        return False
    return resolve_model(*MDX_MODEL) is not None


def _mdx_separate_region(
    clip: np.ndarray,
    sample_rate: int,
    separator: Any,
    work_dir: Path,
    tag: str,
) -> tuple[np.ndarray, np.ndarray] | None:
    in_path = work_dir / f"mdx_in_{tag}.wav"
    sf.write(str(in_path), clip, sample_rate, subtype="FLOAT")
    try:
        outputs = separator.separate(str(in_path))
    except Exception:
        _LOG.debug("MDX region separation failed", exc_info=True)
        return None
    def _resolve(p: Any) -> Path:
        path = Path(str(p))
        return path if path.is_absolute() or path.exists() else work_dir / path

    inst = next(
        (_resolve(p) for p in outputs if "instrumental" in Path(str(p)).name.lower() or "no_vocal" in Path(str(p)).name.lower()),
        None,
    )
    vocal = next((_resolve(p) for p in outputs if "vocal" in Path(str(p)).name.lower()), None)
    if inst is None or vocal is None or not inst.is_file() or not vocal.is_file():
        return None
    a, _ = sf.read(str(inst), dtype="float32")
    b, _ = sf.read(str(vocal), dtype="float32")
    return np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)


def separate_stems(
    source_samples: np.ndarray,
    utterances: list[Any],
    sample_rate: int,
    engine: str = "band-split",
    preserve_mask: np.ndarray | None = None,
    work_dir: str | Path | None = None,
) -> StemPair:
    """Separate speech from background; MDX only inside speech windows when available."""
    source = np.asarray(source_samples, dtype=np.float32)
    if not str(engine).lower().startswith("mdx") or not mdx_available():
        return band_split_stems(source, utterances, sample_rate, preserve_mask=preserve_mask)

    ModelResidencyManager.instance().acquire("mdx-net", estimated_mb=900)
    base = band_split_stems(source, utterances, sample_rate, preserve_mask=preserve_mask)
    wdir = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="autodub-mdx-"))
    wdir.mkdir(parents=True, exist_ok=True)
    model_path = resolve_model(*MDX_MODEL)
    assert model_path is not None
    try:
        from audio_separator.separator import Separator  # type: ignore[import-not-found]

        sep = Separator(output_dir=str(wdir), model_file_dir=str(model_path.parent))
        sep.load_model(model_filename=model_path.name)
    except Exception:
        _LOG.warning("MDX separator failed to load; using band-split stems", exc_info=True)
        return base

    regions = _merged_speech_regions(utterances, source.size / float(sample_rate))
    background = base.background.copy()
    vocal = base.vocal.copy()
    processed = 0
    for idx, (s, e) in enumerate(regions):
        s0 = max(0, int(round(s * sample_rate)))
        s1 = min(source.size, int(round(e * sample_rate)))
        if s1 - s0 < int(0.25 * sample_rate):
            continue
        res = _mdx_separate_region(source[s0:s1], sample_rate, sep, wdir, f"{idx:04d}")
        if res is None:
            continue
        bg_clip, voc_clip = res
        m = min(s1 - s0, bg_clip.size, voc_clip.size)
        background[s0 : s0 + m] = bg_clip[:m]
        vocal[s0 : s0 + m] = voc_clip[:m]
        processed += 1
    return StemPair(background, vocal, "mdx-onnx-windowed", processed)
