"""FFmpeg / FFprobe media wrappers and synthetic test video generator."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from autodub import cpp
from autodub.core.errors import StageExecutionError


def probe_media(media_path: str | Path) -> dict[str, Any]:
    """Run ffprobe on an input video or audio file and return media metadata."""
    p = Path(media_path)
    if not p.exists():
        raise StageExecutionError(f"Input media file does not exist: {p}")

    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration:stream=index,codec_type,sample_rate,channels,r_frame_rate,width,height",
        "-of", "json",
        str(p),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise StageExecutionError(f"ffprobe failed on {p}: {proc.stderr}")

    info = json.loads(proc.stdout or "{}")
    duration_sec = float(info.get("format", {}).get("duration", 0.0) or 0.0)
    sample_rate = 48000
    channels = 1
    fps = 30.0
    has_video = False

    for stream in info.get("streams", []):
        ctype = stream.get("codec_type")
        if ctype == "video":
            has_video = True
            r_fps = stream.get("r_frame_rate", "30/1")
            if "/" in r_fps:
                num, den = r_fps.split("/", 1)
                if float(den) > 0:
                    fps = float(num) / float(den)
            else:
                fps = float(r_fps or 30.0)
        elif ctype == "audio":
            sample_rate = int(stream.get("sample_rate") or 48000)
            channels = int(stream.get("channels") or 1)

    return {
        "path": str(p.resolve()),
        "sample_rate": sample_rate,
        "channels": channels,
        "duration_sec": duration_sec,
        "fps": round(fps, 3),
        "has_video": has_video,
    }


def extract_audio_pcm(
    media_path: str | Path,
    out_wav_path: str | Path,
    sample_rate: int = 48000,
    channels: int = 1,
) -> Path:
    """Decode input media audio to 48 kHz PCM WAV via ffmpeg."""
    src = Path(media_path)
    dst = Path(out_wav_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(src),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", str(sample_rate),
        "-ac", str(channels),
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise StageExecutionError(f"ffmpeg audio extraction failed: {proc.stderr}")
    return dst


def synthesize_espeak_clip(
    text: str,
    voice: str = "en-us",
    pitch: int = 50,
    speed_wpm: int = 165,
    target_sr: int = 48000,
) -> np.ndarray:
    """Synthesize clean speech audio via espeak-ng and resample to 48kHz via C++ core."""
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        subprocess.run(
            [
                "espeak-ng",
                "-v", voice,
                "-p", str(pitch),
                "-s", str(speed_wpm),
                "-w", str(tmp_path),
                text,
            ],
            check=True,
            capture_output=True,
        )
        samples, sr = cpp.read_audio_wav(str(tmp_path))
    finally:
        tmp_path.unlink(missing_ok=True)

    # Trim leading/trailing digital silence and compact long internal pauses (> 70ms -> 35ms)
    abs_s = np.abs(samples)
    active = np.where(abs_s > 0.005)[0]
    if active.size > 0:
        pad = int(0.012 * sr)
        s0 = max(0, int(active[0]) - pad)
        s1 = min(samples.size, int(active[-1]) + pad)
        samples = samples[s0:s1]

        # Compact excessive internal pauses from espeak-ng punctuation
        hop = max(1, int(0.010 * sr))
        n_frames = samples.size // hop
        if n_frames > 8:
            keep_chunks: list[np.ndarray] = []
            silent_run = 0
            max_silent_frames = 4  # 40ms max inter-word pause
            for fi in range(n_frames):
                chunk = samples[fi * hop : (fi + 1) * hop]
                if float(np.max(np.abs(chunk))) < 0.006:
                    silent_run += 1
                    if silent_run <= max_silent_frames:
                        keep_chunks.append(chunk)
                else:
                    silent_run = 0
                    keep_chunks.append(chunk)
            rem = samples[n_frames * hop :]
            if rem.size > 0:
                keep_chunks.append(rem)
            if keep_chunks:
                samples = np.concatenate(keep_chunks)

    if sr != target_sr and samples.size > 0:
        samples = cpp.polyphase_resample(samples, int(sr), int(target_sr), 16)
    return np.asarray(samples, dtype=np.float32)


def generate_demo_video(
    video_path: str | Path,
    duration_sec: float = 12.0,
    sample_rate: int = 48000,
    utterances_spec: list[dict[str, Any]] | None = None,
) -> Path:
    """Generate a realistic test MP4 video with multi-utterance spoken English dialogue,
    ambient stereo bed, and companion transcript metadata for deterministic testing.
    """
    out_p = Path(video_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if utterances_spec is None:
        utterances_spec = [
            {
                "utt_id": "utt_001",
                "speaker_id": "spk_00",
                "start_sec": 0.45,
                "end_sec": 2.30,
                "text_src": "I don't think that's a good idea.",
                "pitch": 48,
                "emotion": "neutral",
            },
            {
                "utt_id": "utt_002",
                "speaker_id": "spk_00",
                "start_sec": 2.85,
                "end_sec": 5.10,
                "text_src": "We need to synchronize every single translated phrase.",
                "pitch": 52,
                "emotion": "confident",
            },
            {
                "utt_id": "utt_003",
                "speaker_id": "spk_01",
                "start_sec": 5.65,
                "end_sec": 7.60,
                "text_src": "Can the voice cloning preserve our natural tone?",
                "pitch": 66,
                "emotion": "question",
            },
            {
                "utt_id": "utt_004",
                "speaker_id": "spk_00",
                "start_sec": 8.05,
                "end_sec": 11.15,
                "text_src": "Yes, timeline lock keeps drift under forty milliseconds.",
                "pitch": 50,
                "emotion": "happy",
            },
        ]

        utterances_spec = [
            u for u in utterances_spec if float(u["end_sec"]) <= duration_sec + 0.05
        ]
        if not utterances_spec:
            utterances_spec = [
                {
                    "utt_id": "utt_001",
                    "speaker_id": "spk_00",
                    "start_sec": 0.20,
                    "end_sec": max(0.80, duration_sec - 0.20),
                    "text_src": "I don't think that's a good idea.",
                    "pitch": 48,
                    "emotion": "neutral",
                }
            ]

    total_samples = int(round(duration_sec * sample_rate))
    t = np.arange(total_samples, dtype=np.float32) / float(sample_rate)

    # Subtle ambient background chord bed (-28 dBFS)
    bg_bed = (
        0.018 * np.sin(2.0 * np.pi * 110.0 * t)
        + 0.012 * np.sin(2.0 * np.pi * 164.81 * t)
        + 0.009 * np.sin(2.0 * np.pi * 220.0 * t)
    ).astype(np.float32)

    vocal_track = np.zeros(total_samples, dtype=np.float32)
    for u in utterances_spec:
        win_sec = float(u["end_sec"]) - float(u["start_sec"])
        target_len = int(round(win_sec * sample_rate))
        raw_clip = synthesize_espeak_clip(
            u["text_src"],
            voice="en-us",
            pitch=int(u.get("pitch", 50)),
            speed_wpm=165,
            target_sr=sample_rate,
        )
        if raw_clip.size > 0 and target_len > 0:
            fitted = cpp.wsola_stretch(raw_clip, float(target_len) / float(raw_clip.size), sample_rate, target_len)
            start_idx = int(round(float(u["start_sec"]) * sample_rate))
            end_idx = min(total_samples, start_idx + fitted.size)
            if end_idx > start_idx:
                vocal_track[start_idx:end_idx] = fitted[: end_idx - start_idx] * 0.75

    full_mix = np.clip(vocal_track + bg_bed, -0.98, 0.98).astype(np.float32)
    norm_mix = cpp.normalize_loudness_r128(full_mix, -23.0, -1.0, sample_rate)

    wav_tmp = out_p.with_suffix(".source_tmp.wav")
    sf.write(str(wav_tmp), norm_mix, sample_rate)

    # Save sidecar ground-truth cues so ASR works offline or with faster-whisper
    sidecar_path = out_p.with_suffix(".cues.json")
    with open(sidecar_path, "w", encoding="utf-8") as f:
        json.dump({"source_lang": "en", "utterances": utterances_spec}, f, indent=2)

    # Generate MP4 video with SMPTE-style studio test card + audio using ffmpeg
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi",
        "-i", f"testsrc2=size=640x360:rate=30:duration={duration_sec}",
        "-i", str(wav_tmp),
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        str(out_p),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wav_tmp.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise StageExecutionError(f"Failed to generate demo video: {proc.stderr}")

    return out_p
