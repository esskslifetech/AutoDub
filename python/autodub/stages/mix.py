"""Stage 11 & 12: Stems, NonVerbalKeep, SceneEQ, dynamic mix and EBU R128 mastering."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autodub import cpp
from autodub.core.config import AutoDubConfig
from autodub.core.contracts import DubProject, FitStrategy
from autodub.models.loader import ModelResidencyManager
from autodub.stages.nonverbal import (
    NonVerbalRegion,
    detect_nonverbal_regions,
    duck_dub_in_regions,
    merge_regions,
    region_mask,
)
from autodub.stages.scene_eq import add_room_send, estimate_room_decay, match_eq
from autodub.stages.stems import band_split_stems, separate_stems
from autodub.voices.safety import embed_audioseal_onnx, embed_audioseal_watermark


def separate_background_stem(
    source_samples: np.ndarray,
    project: DubProject,
    sample_rate: int = 48000,
    preserve_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Backward-compatible wrapper over the stems module (band split)."""
    ModelResidencyManager.instance().acquire("band-split", estimated_mb=64)
    pair = band_split_stems(source_samples, list(project.utterances), sample_rate, preserve_mask)
    return pair.background, pair.vocal


def _duck_clip_for_regions(
    clip: np.ndarray,
    clip_start_sec: float,
    regions: list[NonVerbalRegion],
    sample_rate: int,
    duck_db: float,
) -> np.ndarray:
    """Duck a placed dub clip under preserved non-verbal performance."""
    if not regions or clip.size == 0:
        return clip
    local = [
        NonVerbalRegion(
            r.start_sec - clip_start_sec,
            r.end_sec - clip_start_sec,
            r.kind,
            r.confidence,
        )
        for r in regions
    ]
    local = [r for r in local if r.end_sec > 0 and r.start_sec < clip.size / float(sample_rate)]
    return duck_dub_in_regions(clip, local, sample_rate, duck_db=duck_db)


def run_mix(
    project: DubProject,
    source_samples: np.ndarray,
    fitted_buffers: dict[tuple[str, str], np.ndarray],
    work_dir: str | Path,
    config: AutoDubConfig,
) -> tuple[DubProject, dict[str, Path]]:
    """Mix dubbed segments over stems; keep non-verbal performance; match the room."""
    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    sr = int(project.media.sample_rate or 48000)

    # NonVerbalKeep: laughs/breaths/cries are performance, not noise.
    preserve_regions = merge_regions(
        detect_nonverbal_regions(source_samples, sr, list(project.utterances))
    )
    preserve_mask = region_mask(preserve_regions, source_samples.size, sr)

    stem_engine = str(config.get("mix", "stem_separator", "band-split"))
    stems = separate_stems(
        source_samples,
        list(project.utterances),
        sr,
        engine=stem_engine,
        preserve_mask=preserve_mask,
        work_dir=wdir / "stems",
    )
    bg_stem, vocal_stem = stems.background, stems.vocal

    mcfg = cpp.MixConfig()
    mcfg.sample_rate = sr
    mcfg.duck_bg = bool(config.get("mix", "duck_bg", True))
    mcfg.bg_gain_db = float(config.get("mix", "bg_bed_gain_db", -6.0))
    mcfg.dub_gain_db = float(config.get("mix", "dub_gain_db", 0.0))
    mcfg.keep_source_stem = bool(config.get("mix", "keep_source_stem", False))
    mcfg.source_stem_gain_db = float(config.get("mix", "source_stem_gain_db", -28.0))
    mcfg.duck_attenuation_db = float(config.get("mix", "duck_attenuation_db", -9.5))
    mcfg.overflow_duck_db = float(config.get("mix", "overflow_duck_db", -16.0))
    mcfg.crossfade_ms = float(config.get("mix", "crossfade_ms", 20.0))
    mcfg.dub_target_lufs = float(config.get("mix", "dub_lufs", -16.0))
    nonverbal_duck_db = float(config.get("mix", "nonverbal_duck_db", -9.0))
    reverb_wet = float(config.get("mix", "reverb_send", 0.08))
    watermark_engine = str(config.get("safety", "watermark_engine", "audioseal"))
    watermark_strength = float(config.get("safety", "watermark_strength", 0.008))

    wm_payload = "autodub:v2"
    for spk in project.speakers:
        if spk.passport and spk.passport.watermark_payload:
            wm_payload = spk.passport.watermark_payload
            break

    mixed_wav_paths: dict[str, Path] = {}
    fade_samples = max(1, int(0.008 * sr))
    base_rms = 0.088
    room_t60 = estimate_room_decay(source_samples, list(project.utterances), sr)

    for track in project.tracks:
        lang = track.target_lang
        track.mix.duck_bg = mcfg.duck_bg
        track.mix.bg_gain_db = mcfg.bg_gain_db
        track.mix.dub_gain_db = mcfg.dub_gain_db
        track.mix.keep_source_stem = mcfg.keep_source_stem

        seg_rms_vals: list[float] = []
        for seg in track.segments:
            raw_clip = fitted_buffers.get((lang, seg.utt_id))
            if raw_clip is not None and raw_clip.size > 0:
                active = raw_clip[np.abs(raw_clip) > 0.008]
                c_rms = (
                    float(np.sqrt(np.mean(active * active)))
                    if active.size > 64
                    else float(np.sqrt(np.mean(raw_clip * raw_clip)))
                )
                if c_rms > 1e-4:
                    seg_rms_vals.append(c_rms)
        med_seg_rms = float(np.median(seg_rms_vals)) if seg_rms_vals else base_rms

        placed_segs: list[cpp.PlacedSegment] = []
        for seg in track.segments:
            raw_clip = fitted_buffers.get((lang, seg.utt_id))
            if raw_clip is None or raw_clip.size == 0:
                continue
            clip = np.ascontiguousarray(raw_clip.copy(), dtype=np.float32)
            clip = _duck_clip_for_regions(
                clip, float(seg.start_sec), preserve_regions, sr, nonverbal_duck_db
            )
            active = clip[np.abs(clip) > 0.008]
            c_rms = (
                float(np.sqrt(np.mean(active * active)))
                if active.size > 64
                else float(np.sqrt(np.mean(clip * clip)))
            )
            if c_rms > 1e-5:
                rel_db = 20.0 * np.log10((c_rms / max(1e-5, med_seg_rms)) + 1e-9)
                rel_lin = float(10.0 ** (np.clip(rel_db, -4.2, 4.2) / 20.0))
                gain = float(np.clip((base_rms * rel_lin) / c_rms, 0.20, 5.0))
                clip = clip * gain

            peak = float(np.max(np.abs(clip)))
            if peak > 0.88:
                clip = clip * (0.88 / peak)

            f_len = min(fade_samples, clip.size // 4)
            if f_len > 2:
                ramp = np.linspace(0.0, 1.0, f_len, dtype=np.float32)
                clip[:f_len] *= ramp
                clip[-f_len:] *= ramp[::-1]

            ps = cpp.PlacedSegment()
            ps.start_sec = float(seg.start_sec)
            ps.end_sec = float(seg.end_sec)
            ps.samples = np.ascontiguousarray(clip, dtype=np.float32)
            ps.is_overflow = bool(seg.fit_strategy == FitStrategy.FIT_OVERFLOW)
            placed_segs.append(ps)

        mixed_audio = cpp.mix_multitrack(bg_stem, vocal_stem, placed_segs, mcfg)

        # SceneEQ: same spectrum, same room as the scene dialogue.
        mixed_audio, _gains = match_eq(mixed_audio, vocal_stem, sr)
        mixed_audio = add_room_send(mixed_audio, room_t60, sr, wet=reverb_wet)

        # Learned AudioSeal mark (ONNX) when installed; the spread-spectrum mark
        # stays as the second, payload-bearing layer.
        marked = None
        if watermark_engine == "audioseal":
            marked = embed_audioseal_onnx(mixed_audio, sample_rate=sr)
        watermarked = embed_audioseal_watermark(
            marked if marked is not None else mixed_audio,
            wm_payload,
            sample_rate=sr,
            strength=watermark_strength,
        )

        out_wav = wdir / f"mixed_{lang}_48k.wav"
        cpp.write_audio_wav(str(out_wav), watermarked, sr)
        mixed_wav_paths[lang] = out_wav

    return project, mixed_wav_paths
