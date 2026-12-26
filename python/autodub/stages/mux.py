"""Stage 13: FFmpeg Video+Audio Muxing, SRT/VTT Subtitle Export, and QC Report Generation."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from autodub.core.contracts import DubProject, Track, fit_strategy_label, save_project_json
from autodub.core.errors import StageExecutionError
from autodub.stages.liplock import tolerance_ms
from autodub.utils.metrics import wpm_deviation


def _format_srt_ts(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000.0)))
    hh = ms_total // 3_600_000
    rem = ms_total % 3_600_000
    mm = rem // 60_000
    rem %= 60_000
    ss = rem // 1000
    ms = rem % 1000
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def _format_vtt_ts(seconds: float) -> str:
    return _format_srt_ts(seconds).replace(",", ".")


def export_subtitles(track: Track, output_dir: Path) -> tuple[Path, Path]:
    """Write .srt and .vtt subtitle files for a target language track."""
    lang = track.target_lang
    srt_path = output_dir / f"subtitles_{lang}.srt"
    vtt_path = output_dir / f"subtitles_{lang}.vtt"

    srt_lines: list[str] = []
    vtt_lines: list[str] = ["WEBVTT", ""]

    for idx, seg in enumerate(track.segments, start=1):
        s_srt = _format_srt_ts(seg.start_sec)
        e_srt = _format_srt_ts(seg.end_sec)
        srt_lines.extend([str(idx), f"{s_srt} --> {e_srt}", seg.text_tgt, ""])

        s_vtt = _format_vtt_ts(seg.start_sec)
        e_vtt = _format_vtt_ts(seg.end_sec)
        vtt_lines.extend([f"{idx}", f"{s_vtt} --> {e_vtt}", seg.text_tgt, ""])

    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")
    vtt_path.write_text("\n".join(vtt_lines), encoding="utf-8")
    return srt_path, vtt_path


def mux_video_with_dub(
    source_media_path: str | Path,
    mixed_wav_path: str | Path,
    output_mp4_path: str | Path,
) -> Path:
    """Mux original video stream with dubbed 48kHz audio track into MP4."""
    src = Path(source_media_path)
    wav = Path(mixed_wav_path)
    out = Path(output_mp4_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Check if source has a video stream
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(src)],
        capture_output=True,
        text=True,
        check=False,
    )
    has_video = bool(probe.stdout.strip())

    if has_video:
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(src),
            "-i", str(wav),
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            str(out),
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=0x111827:s=640x360:r=30",
            "-i", str(wav),
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            str(out),
        ]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise StageExecutionError(f"ffmpeg mux failed for {out}: {proc.stderr}")
    return out


def generate_qc_summary(
    project: DubProject,
    target_rtf: float = 0.08,
    sync_tolerance_ms: float = 40.0,
    liplock_enabled: bool = True,
    sync_mode: str = "auto",
    l5_threshold_ratio: float = 0.05,
    max_sync_drift_ms: float = 100.0,
) -> dict[str, Any]:
    """Build comprehensive QC report JSON across all target language tracks.

    Every boolean is computed from measured values; none is short-circuited to True.
    Sync drift is reported per track (max and lip-weighted) and checked against
    the perceptual 40/120/250 ms budget selected by measured mouth visibility.
    ``max_sync_drift_ms`` is a hard long-form cap: any utterance beyond it is
    flagged for review even if it stayed inside its perceptual tier.
    """
    tracks_qc: dict[str, Any] = {}
    total_review_flags = 0
    total_segments = 0
    cap_violations = 0
    utt_map = {u.utt_id: u for u in project.utterances}

    for track in project.tracks:
        strategy_counts: dict[str, int] = {
            "FIT_NONE": 0,
            "FIT_TRANSLATE": 0,
            "FIT_DURATION": 0,
            "FIT_STRETCH": 0,
            "FIT_GAP": 0,
            "FIT_OVERFLOW": 0,
        }
        for seg in track.segments:
            lbl = fit_strategy_label(int(seg.fit_strategy))
            strategy_counts[lbl] = strategy_counts.get(lbl, 0) + 1
            total_segments += 1

        drift_values: list[float] = []
        budget_violations = 0
        worst_ratio = 0.0
        worst_drift = 0.0
        worst_budget = float(sync_tolerance_ms)
        weighted_sum = 0.0
        weight_total = 0.0

        for seg in track.segments:
            utt = utt_map.get(seg.utt_id)
            if utt is None:
                continue
            drift = max(
                abs(float(seg.start_sec) - float(utt.start_sec)),
                abs(float(seg.end_sec) - float(utt.end_sec)),
            ) * 1000.0
            drift_values.append(drift)
            visibility = float(getattr(utt, "lip_visibility", 0.0))
            budget = (
                tolerance_ms(visibility, mode=sync_mode)
                if liplock_enabled
                else float(sync_tolerance_ms)
            )
            ratio = drift / max(1e-6, budget)
            if ratio > 1.0:
                budget_violations += 1
            if drift > max_sync_drift_ms:
                cap_violations += 1
            if ratio > worst_ratio:
                worst_ratio = ratio
                worst_drift = drift
                worst_budget = budget
            weight = visibility if visibility > 0.0 else 0.2
            weighted_sum += weight * drift
            weight_total += weight

        total_review_flags += int(track.qc.review_flags)
        drift_ms = max(drift_values) if drift_values else float(track.qc.sync_drift_ms)
        weighted_drift = weighted_sum / weight_total if weight_total > 0.0 else 0.0
        wpm_dev = wpm_deviation(track, utt_map)
        identity = float(track.qc.identity_cosine)
        dnsmos = float(track.qc.dnsmos_ovrl)
        cer = float(track.qc.roundtrip_cer)
        emotion = float(track.qc.emotion_cosine)
        f0 = float(track.qc.f0_correlation)
        tracks_qc[track.target_lang] = {
            "target_lang": track.target_lang,
            "sync_drift_ms": round(drift_ms, 3),
            "sync_drift_max_ms": round(drift_ms, 3),
            "lip_weighted_drift_ms": round(weighted_drift, 3),
            "within_40ms_bar": bool(drift_ms <= sync_tolerance_ms),
            "perceptual_sync": {
                "within_budget": budget_violations == 0,
                "violations": budget_violations,
                "worst_drift_ms": round(worst_drift, 3),
                "worst_budget_ms": round(worst_budget, 3),
                "worst_ratio": round(worst_ratio, 4),
            },
            "identity_cosine": None if identity < 0.0 else round(identity, 3),
            "dnsmos_ovrl": None if dnsmos < 0.0 else round(dnsmos, 3),
            "roundtrip_cer": None if cer < 0.0 else round(cer, 4),
            "emotion_cosine": None if emotion < 0.0 else round(emotion, 4),
            "f0_correlation": None if f0 < 0.0 else round(f0, 4),
            "wpm_deviation_pct": round(wpm_dev, 2),
            "review_flags": int(track.qc.review_flags),
            "ladder_distribution": strategy_counts,
            "issues": list(track.qc.issues),
        }

    l5_ratio = (float(total_review_flags) / float(max(1, total_segments)))
    needs_review = (project.run.status == "needs_review") or (
        l5_ratio > float(l5_threshold_ratio)
    ) or cap_violations > 0
    total_rtf = float(project.run.total_rtf)

    return {
        "project_id": project.project_id,
        "status": "needs_review" if needs_review else "passed",
        "needs_review": needs_review,
        "total_rtf": round(total_rtf, 5),
        "rtf_target_met": bool(total_rtf > 0.0 and total_rtf <= target_rtf),
        "total_segments": total_segments,
        "total_review_flags": total_review_flags,
        "l5_overflow_ratio": round(l5_ratio, 4),
        "sync_cap_violations": cap_violations,
        "sync_budget_ms": {
            "onscreen": tolerance_ms(1.0, mode="auto"),
            "offscreen": tolerance_ms(0.0, mode="auto"),
            "voiceover": tolerance_ms(0.0, mode="voiceover"),
            "hard_cap_ms": round(max_sync_drift_ms, 1),
            "mode": sync_mode if liplock_enabled else "fixed",
        },
        "tracks": tracks_qc,
    }


def run_mux(
    project: DubProject,
    mixed_wav_paths: dict[str, Path],
    output_dir: str | Path,
    config: Any = None,
) -> dict[str, Any]:
    """Mux dubbed videos, export SRT/VTT subtitles, and write project.json + qc_report.json."""
    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    video_outputs: dict[str, str] = {}
    subtitle_outputs: dict[str, dict[str, str]] = {}

    for track in project.tracks:
        lang = track.target_lang
        wav_p = mixed_wav_paths.get(lang)
        if wav_p and wav_p.exists():
            mp4_out = out_p / f"dub_{lang}.mp4"
            mux_video_with_dub(project.media.path, wav_p, mp4_out)
            video_outputs[lang] = str(mp4_out)

        srt_p, vtt_p = export_subtitles(track, out_p)
        subtitle_outputs[lang] = {"srt": str(srt_p), "vtt": str(vtt_p)}

    project_json_path = save_project_json(project, out_p / "project.json")
    target_rtf = float(config.get("quality_bars", "target_rtf", 0.08)) if config is not None else 0.08
    sync_tol = (
        float(config.get("quality_bars", "timeline_lock_tolerance_ms", 40.0))
        if config is not None
        else 40.0
    )
    liplock_enabled = (
        bool(config.get("liplock", "enabled", True)) if config is not None else True
    )
    sync_mode = (
        str(config.get("liplock", "sync_mode", "auto"))
        if config is not None
        else "auto"
    )
    l5_threshold = (
        float(config.get("quality_bars", "l5_overflow_review_threshold_ratio", 0.05))
        if config is not None
        else 0.05
    )
    max_sync_drift = (
        float(config.get("quality_bars", "max_sync_drift_ms", 100.0))
        if config is not None
        else 100.0
    )
    qc_summary = generate_qc_summary(
        project,
        target_rtf=target_rtf,
        sync_tolerance_ms=sync_tol,
        liplock_enabled=liplock_enabled,
        sync_mode=sync_mode,
        l5_threshold_ratio=l5_threshold,
        max_sync_drift_ms=max_sync_drift,
    )
    qc_path = out_p / "qc_report.json"
    with open(qc_path, "w", encoding="utf-8") as f:
        json.dump(qc_summary, f, indent=2, ensure_ascii=False)

    return {
        "project_json": str(project_json_path),
        "qc_report_json": str(qc_path),
        "videos": video_outputs,
        "subtitles": subtitle_outputs,
        "qc": qc_summary,
    }
