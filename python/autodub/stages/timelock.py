"""Stage 10: Timeline Lock DSP — C++ L1-L5 Resolution Ladder & QC Evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autodub import cpp
from autodub.core.config import AutoDubConfig
from autodub.core.contracts import DubProject, FitStrategy, QCReport, unpack_embedding
from autodub.stages.liplock import tolerance_ms
from autodub.stages.voiceprint import compute_identity_cosine
from autodub.utils.metrics import wpm_deviation
from autodub.voices.enroll import extract_speaker_embedding_256d


def run_timelock(
    project: DubProject,
    synth_buffers: dict[tuple[str, str], np.ndarray],
    l1_flags: dict[tuple[str, str], bool],
    l2_flags: dict[tuple[str, str], bool],
    work_dir: str | Path,
    config: AutoDubConfig,
) -> tuple[DubProject, dict[tuple[str, str], np.ndarray], bool]:
    """Execute C++ TimelineFitter (L1-L5 ladder) per track and populate QCReport.

    Returns (project, fitted_buffers, pipeline_needs_review).
    """
    wdir = Path(work_dir)
    sr = int(project.media.sample_rate or 48000)
    media_dur = float(project.media.duration_sec or 10.0)

    cues_path = Path(project.media.path).with_suffix(".cues.json")
    is_neural_media = not cues_path.exists()

    stretch_dev = float(config.get("timelock", "l3_max_stretch_deviation", 0.15))
    base_tolerance = float(config.get("timelock", "lock_tolerance_ms", 40.0))
    sync_mode = str(config.get("liplock", "sync_mode", "auto")).strip().lower()

    def make_fcfg(tolerance_ms_value: float) -> cpp.FitterConfig:
        fcfg = cpp.FitterConfig()
        fcfg.sample_rate = sr
        fcfg.lock_tolerance_ms = float(tolerance_ms_value)
        fcfg.l3_min_ratio = 0.88 if is_neural_media else (1.0 - stretch_dev)
        fcfg.l3_max_ratio = 1.08 if is_neural_media else (1.0 + stretch_dev)
        fcfg.l3_algorithm = str(config.get("timelock", "l3_algorithm", "wsola"))
        fcfg.l4_min_silence_ms = float(config.get("timelock", "l4_min_silence_ms", 120.0))
        fcfg.l4_max_steal_ratio = 0.70 if is_neural_media else float(config.get("timelock", "l4_max_steal_ratio", 0.40))
        fcfg.l5_crossfade_ms = float(config.get("timelock", "l5_crossfade_ms", 20.0))
        fcfg.enable_pause_squeeze = bool(config.get("timelock", "enable_pause_squeeze", True))
        fcfg.pause_max_ms = float(config.get("timelock", "pause_max_ms", 120.0))
        fcfg.pause_target_ms = float(config.get("timelock", "pause_target_ms", 75.0))
        fcfg.breath_keep_ratio = float(config.get("timelock", "breath_keep_ratio", 0.70))
        fcfg.elastic_min_ratio = float(config.get("timelock", "elastic_min_ratio", 0.80))
        fcfg.elastic_max_ratio = float(config.get("timelock", "elastic_max_ratio", 1.25))
        return fcfg

    base_fcfg = make_fcfg(base_tolerance)
    base_fitter = cpp.TimelineFitter(base_fcfg)
    fitters: dict[float, cpp.TimelineFitter] = {round(base_tolerance, 1): base_fitter}

    def fitter_for(utt: object) -> cpp.TimelineFitter:
        if not bool(config.get("liplock", "enabled", True)):
            return base_fitter
        vis = float(getattr(utt, "lip_visibility", 0.0))
        tol = round(tolerance_ms(vis, mode=sync_mode), 1)
        if tol not in fitters:
            fitters[tol] = cpp.TimelineFitter(make_fcfg(tol))
        return fitters[tol]

    fcfg = base_fcfg
    l5_thresh_ratio = float(config.get("quality_bars", "l5_overflow_review_threshold_ratio", 0.05))

    speech_ivs = [
        cpp.SpeechInterval(u.utt_id, float(u.start_sec), float(u.end_sec))
        for u in project.utterances
    ]
    utt_index_map = {u.utt_id: idx for idx, u in enumerate(project.utterances)}
    utt_map = {u.utt_id: u for u in project.utterances}
    spk_map = {s.speaker_id: s for s in project.speakers}

    fitted_buffers: dict[tuple[str, str], np.ndarray] = {}
    any_track_needs_review = False

    for track in project.tracks:
        lang = track.target_lang
        # Each target language track gets its own fresh GapMap instance
        gap_map = cpp.GapMap(
            speech_ivs,
            media_dur,
            fcfg.l4_min_silence_ms,
            fcfg.l4_max_steal_ratio,
        )

        seg_dir = wdir / "segments" / lang
        seg_dir.mkdir(parents=True, exist_ok=True)

        drifts_ms: list[float] = []
        identity_scores: list[float] = []
        review_flags = 0
        issues: list[str] = []

        for seg in track.segments:
            utt = utt_map.get(seg.utt_id)
            if utt is None:
                continue
            u_idx = utt_index_map[seg.utt_id]
            raw_audio = synth_buffers.get((lang, seg.utt_id), np.zeros(int(sr * 0.5), dtype=np.float32))
            was_l1 = bool(l1_flags.get((lang, seg.utt_id), False))
            was_l2 = bool(l2_flags.get((lang, seg.utt_id), False))

            fit_res = fitter_for(utt).fit_segment(
                seg.utt_id,
                u_idx,
                float(utt.start_sec),
                float(utt.end_sec),
                raw_audio,
                gap_map,
                was_l1,
                was_l2,
            )

            fitted_audio = fit_res.fitted_audio
            fitted_buffers[(lang, seg.utt_id)] = fitted_audio

            seg_wav = seg_dir / f"{seg.utt_id}.wav"
            cpp.write_audio_wav(str(seg_wav), fitted_audio, sr)

            seg.start_sec = round(float(fit_res.locked_start_sec), 4)
            seg.end_sec = round(float(fit_res.locked_end_sec), 4)
            seg.synth_duration_sec = round(float(fit_res.synth_duration_sec), 4)
            seg.fit_strategy = int(fit_res.strategy)
            seg.fit_ratio = round(float(fit_res.fit_ratio), 4)
            seg.audio_path = str(seg_wav)

            drift = max(abs(float(fit_res.start_drift_ms)), abs(float(fit_res.end_drift_ms)))
            drifts_ms.append(drift)

            # Honest identity cosine: cos(SE(dub), SE(ref)) with no blend and no MOS mapping.
            spk = spk_map.get(utt.speaker_id)
            if spk and spk.embedding:
                ref_emb = unpack_embedding(spk.embedding)
                dub_emb, _ = extract_speaker_embedding_256d(fitted_audio, sr)
                identity_scores.append(compute_identity_cosine(dub_emb, ref_emb))

            if fit_res.needs_review or int(fit_res.strategy) == FitStrategy.FIT_OVERFLOW:
                review_flags += 1
                issues.append(
                    f"[{lang}] Segment {seg.utt_id} triggered L5 FIT_OVERFLOW "
                    f"(synth={fit_res.synth_duration_sec:.2f}s vs win={utt.end_sec - utt.start_sec:.2f}s, "
                    f"overflow={fit_res.end_drift_ms:.1f}ms)."
                )

        num_segs = max(1, len(track.segments))
        l5_ratio = float(review_flags) / float(num_segs)
        if l5_ratio > l5_thresh_ratio:
            any_track_needs_review = True
            issues.insert(
                0,
                f"needs_review: L5 overflow fired on {review_flags}/{num_segs} segments "
                f"({l5_ratio * 100.0:.1f}% > {l5_thresh_ratio * 100.0:.1f}% threshold).",
            )

        max_drift = float(np.max(drifts_ms)) if drifts_ms else 0.0
        mean_identity = float(np.mean(identity_scores)) if identity_scores else -1.0
        measured_wpm_dev = float(wpm_deviation(track, utt_map))

        track.qc.CopyFrom(
            QCReport(
                sync_drift_ms=round(max_drift, 3),
                speaker_similarity=round(mean_identity, 3),
                identity_cosine=round(mean_identity, 3),
                wpm_deviation=round(measured_wpm_dev, 2),
                review_flags=review_flags,
                issues=issues,
            )
        )

    return project, fitted_buffers, any_track_needs_review
