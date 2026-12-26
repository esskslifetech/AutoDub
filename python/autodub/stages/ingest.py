"""Stage 0: Media Ingest — yt-dlp URL download, ffprobe inspection, 48kHz PCM decode, and -23 LUFS normalization."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from autodub import cpp
from autodub.core.config import AutoDubConfig
from autodub.core.contracts import DubProject, MediaInfo
from autodub.core.errors import StageExecutionError
from autodub.utils.lang import normalize_lang_code
from autodub.utils.media import extract_audio_pcm, probe_media


def is_url(path_or_url: str | Path) -> bool:
    s = str(path_or_url).strip()
    return s.startswith("http://") or s.startswith("https://") or s.startswith("youtu.be/")


def download_youtube_video(url: str, dest_dir: Path) -> Path:
    """Download a YouTube/remote video to MP4 using yt-dlp."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = dest_dir / "source_video.mp4"
    if out_mp4.exists() and out_mp4.stat().st_size > 10000:
        return out_mp4

    cmd = [
        "yt-dlp",
        "--no-playlist",
        "-f",
        "bestvideo[height<=480][ext=mp4]+bestaudio[ext=m4a]/best[height<=480][ext=mp4]/best[ext=mp4]/best",
        "--merge-output-format",
        "mp4",
        "-o",
        str(dest_dir / "source_video.%(ext)s"),
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out_mp4.exists():
        raise StageExecutionError(f"yt-dlp failed to download {url}: {proc.stderr}")
    return out_mp4


def run_ingest(
    project: DubProject,
    input_media_path: str | Path,
    work_dir: str | Path,
    config: AutoDubConfig,
    source_lang: str = "en",
) -> tuple[DubProject, np.ndarray, Path]:
    """Download if URL, probe media, decode to 48kHz mono PCM, and loudness-normalize to -23 LUFS in C++."""
    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)

    if is_url(input_media_path):
        local_media = download_youtube_video(str(input_media_path), wdir)
    else:
        local_media = Path(input_media_path)

    meta = probe_media(local_media)
    target_sr = int(config.get("ingest", "target_sample_rate", 48000))
    target_ch = int(config.get("ingest", "target_channels", 1))
    norm_lufs = float(config.get("ingest", "normalize_lufs", -23.0))
    tp_dbfs = float(config.get("ingest", "true_peak_dbfs", -1.0))

    raw_wav = wdir / "source_raw_48k.wav"
    extract_audio_pcm(local_media, raw_wav, sample_rate=target_sr, channels=target_ch)

    samples, sr = cpp.read_audio_wav(str(raw_wav))
    if sr != target_sr:
        samples = cpp.polyphase_resample(samples, int(sr), target_sr, 16)

    norm_samples = cpp.normalize_loudness_r128(samples, norm_lufs, tp_dbfs, target_sr)
    norm_wav = wdir / "source_norm_48k.wav"
    cpp.write_audio_wav(str(norm_wav), norm_samples, target_sr)

    actual_dur = float(norm_samples.size) / float(target_sr)
    media_dur = meta["duration_sec"] if meta["duration_sec"] > 0 else actual_dur

    project.media.CopyFrom(
        MediaInfo(
            path=meta["path"],
            sample_rate=target_sr,
            channels=target_ch,
            duration_sec=media_dur,
            fps=float(meta["fps"]),
            source_lang=normalize_lang_code(source_lang),
        )
    )
    return project, norm_samples, norm_wav
