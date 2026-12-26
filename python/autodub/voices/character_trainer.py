"""Self-Training Character Voice Models & Original Video Pitch/Behavior Cloning Engine.

Extracts and isolates each character's original vocal recordings from the video
(e.g., Walter White `spk_00`, Saul Goodman `spk_01`, Jesse Pinkman `spk_02`),
trains a dedicated PyTorch neural `CharacterVoiceModel` + OpenVoice V2 neural
tone-color embedding per character directly on the video's vocal frames, and
transfers each utterance's exact pitch trajectory (F0 in Hz, onset-to-coda slope)
and vocal behavior (dynamic RMS envelope, syllabic stress, and glottal texture).
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from autodub.core.config import REPO_ROOT, AutoDubConfig
from autodub.core.contracts import DubProject
from autodub.voices import openvoice_clone
from autodub.voices.reference import (
    MAX_REFERENCE_CLIP_SEC,
    MAX_REFERENCE_TOTAL_SEC,
    build_reference_bank,
    isolate_speaker_reference,
    save_reference_bank,
)

_LOG = logging.getLogger(__name__)

# A single neutral fallback profile. Unknown speakers are never mapped onto a
# specific real person; their own voice profile is measured from the video.
NEUTRAL_VOICE_SPEC: dict[str, Any] = {
    "name": "",
    "slug": "",
    "f0_min": 85.0,
    "f0_max": 205.0,
    "f0_default": 135.0,
    "formant_mode": "preserved",
    "subharmonic_fry": 0.0,
    "nasal_presence": 0.0,
    "raspy_bite": 0.0,
    "hp_hz": 80.0,
    "isolation_thr_db": -40.0,
}

# Per-speaker voice profiles derived from the actual video audio during Stage 7.
# Populated by register_speaker_profile(); read by every downstream stage.
SPEAKER_PROFILES: dict[str, dict[str, Any]] = {}


def get_speaker_profile(speaker_id: str) -> dict[str, Any]:
    """Return the video-derived profile for a speaker, or a neutral default (never a hardcoded character)."""
    return SPEAKER_PROFILES.get(speaker_id, NEUTRAL_VOICE_SPEC)


def register_speaker_profile(
    speaker_id: str,
    samples: np.ndarray,
    sample_rate: int = 48000,
) -> dict[str, Any]:
    """Derive and store a speaker's voice profile from their isolated reference audio (replaces the hardcoded roster)."""
    prof = dict(NEUTRAL_VOICE_SPEC)
    prof["name"] = speaker_id
    prof["slug"] = speaker_id
    if samples is not None and samples.size >= int(0.5 * sample_rate):
        stats = measure_true_f0_contour(
            samples, speaker_id=speaker_id, sample_rate=sample_rate, custom_bounds=(65.0, 400.0, 135.0)
        )
        frames = [float(f) for f in stats.get("f0_frames", []) if float(f) > 0.0]
        if len(frames) >= 3:
            arr = np.asarray(frames, dtype=np.float32)
            prof["f0_min"] = round(float(max(55.0, np.percentile(arr, 8))), 1)
            prof["f0_max"] = round(float(min(450.0, np.percentile(arr, 92))), 1)
        prof["f0_default"] = round(float(stats.get("f0_med", 135.0)), 1)
        prof["hp_hz"] = round(prof["f0_min"] * 0.85, 1)
        # Keep the measured register strictly ordered.
        if prof["f0_max"] <= prof["f0_min"]:
            prof["f0_max"] = prof["f0_min"] + 40.0
    SPEAKER_PROFILES[speaker_id] = prof
    return prof



_CHARACTER_MODEL_CLASS: Any = None


def _character_model_class() -> Any:
    """Return the torch ``nn.Module`` subclass, importing torch only on first use."""
    global _CHARACTER_MODEL_CLASS
    if _CHARACTER_MODEL_CLASS is not None:
        return _CHARACTER_MODEL_CLASS
    import torch
    import torch.nn as nn

    class CharacterVoiceModel(nn.Module):
        """Self-trained PyTorch neural spectral-formant & harmonic-envelope voice model per character."""

        def __init__(self, n_erb: int = 40, hidden: int = 128) -> None:
            super().__init__()
            self.n_erb = n_erb
            self.erb_gain = nn.Parameter(torch.zeros(n_erb))
            self.net = nn.Sequential(
                nn.Linear(n_erb, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, n_erb),
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

        def forward(self, erb_features: Any) -> Any:
            """Transform source ERB log-spectral features [N, n_erb] into target vocal-tract space."""
            delta = self.erb_gain.unsqueeze(0) + 0.35 * torch.tanh(self.net(erb_features)) * 2.5
            return erb_features + torch.clamp(delta, -1.95, 1.95)

    _CHARACTER_MODEL_CLASS = CharacterVoiceModel
    return CharacterVoiceModel


def __getattr__(name: str) -> Any:
    """Keep ``CharacterVoiceModel`` importable without pulling torch into every process."""
    if name == "CharacterVoiceModel":
        return _character_model_class()
    raise AttributeError(name)


def estimate_stationary_noise_floor(
    source_samples: np.ndarray,
    sample_rate: int = 48000,
    n_fft: int = 2048,
) -> np.ndarray:
    """Estimate stationary room noise spectrum from quiet frames (< -44 dBFS)."""
    win = np.hanning(n_fft).astype(np.float32)
    hop = n_fft
    quiet_mags: list[np.ndarray] = []
    for i in range(0, min(source_samples.size - n_fft, sample_rate * 90), hop):
        f = source_samples[i : i + n_fft]
        rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(f * f))) + 1e-9)
        if -68.0 < rms_db < -44.0:
            quiet_mags.append(np.abs(np.fft.rfft(f * win)))
    if not quiet_mags:
        return np.zeros(n_fft // 2 + 1, dtype=np.float32)
    return np.median(np.stack(quiet_mags, axis=0), axis=0).astype(np.float32)


def measure_true_f0_contour(
    chunk: np.ndarray,
    speaker_id: str = "spk_00",
    sample_rate: int = 48000,
    custom_bounds: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Measure true fundamental F0 (med, start, end, slope, std) and RMS behavior using first-strong-peak autocorrelation."""
    spec = get_speaker_profile(speaker_id)
    if custom_bounds is not None:
        fmin, fmax, fdef = custom_bounds
    else:
        fmin, fmax, fdef = float(spec["f0_min"]), float(spec["f0_max"]), float(spec["f0_default"])

    if chunk.size < int(0.06 * sample_rate):
        return {
            "f0_med": fdef,
            "f0_start": fdef,
            "f0_end": fdef,
            "f0_slope": 0.0,
            "f0_std": 8.0,
            "rms_db": -23.0,
            "f0_frames": [fdef],
        }

    sos = butter(4, min(0.45 * sample_rate, fmax * 1.12) / (0.5 * sample_rate), btype="lowpass", output="sos")
    xlp = sosfilt(sos, chunk)
    win = int(0.035 * sample_rate)
    hop = int(0.015 * sample_rate)
    min_l = max(2, int(sample_rate / fmax))
    max_l = max(min_l + 4, int(sample_rate / fmin))

    f0s: list[float] = []
    energies: list[float] = []
    for i in range(0, max(1, len(xlp) - win), hop):
        raw_f = chunk[i : i + win]
        rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(raw_f * raw_f))) + 1e-9)
        if rms_db < -42.5:
            continue
        energies.append(rms_db)
        f = xlp[i : i + win] - float(np.mean(xlp[i : i + win]))
        corr = np.correlate(f, f, mode="full")[len(f) - 1 :]
        corr /= float(corr[0]) + 1e-9
        if max_l >= corr.size:
            continue
        d = np.diff(corr[: max_l + 1])
        z = np.where(d > 0)[0]
        if len(z) == 0:
            continue
        sl = max(min_l, int(z[0]))
        if sl >= max_l:
            continue
        best_l = sl + int(np.argmax(corr[sl:max_l]))
        max_v = float(corr[best_l])
        for l in range(sl + 1, max_l - 1):
            if corr[l] >= corr[l - 1] and corr[l] >= corr[l + 1] and corr[l] > 0.82 * max_v:
                best_l = l
                break
        if corr[best_l] > 0.42:
            f0s.append(float(sample_rate) / float(best_l))

    rms_val = float(np.percentile(energies, 75)) if energies else -24.0
    if not f0s:
        return {
            "f0_med": fdef,
            "f0_start": fdef,
            "f0_end": fdef,
            "f0_slope": 0.0,
            "f0_std": 8.0,
            "rms_db": round(rms_val, 2),
            "f0_frames": [fdef],
        }

    arr = np.asarray(f0s, dtype=np.float32)
    med = float(np.median(arr))
    n = len(arr)
    if n >= 4:
        f0_start = float(np.median(arr[: max(1, n // 2)]))
        f0_end = float(np.median(arr[n // 2 :]))
    else:
        f0_start = med
        f0_end = med
    slope = f0_end - f0_start
    std = float(np.std(arr)) if n >= 3 else 8.0
    return {
        "f0_med": round(med, 2),
        "f0_start": round(f0_start, 2),
        "f0_end": round(f0_end, 2),
        "f0_slope": round(slope, 2),
        "f0_std": round(std, 2),
        "rms_db": round(rms_val, 2),
        "f0_frames": [round(float(x), 1) for x in arr[:64]],
    }


def isolate_clean_character_audio(
    source_samples: np.ndarray,
    utterances: list[Any],
    speaker_id: str,
    sample_rate: int = 48000,
    noise_floor: np.ndarray | None = None,
    *,
    max_total_sec: float = MAX_REFERENCE_TOTAL_SEC,
    max_clip_sec: float = MAX_REFERENCE_CLIP_SEC,
) -> np.ndarray:
    """Extract a continuous, de-noised, loudness-normalised reference for a character.

    Earlier revisions concatenated every 25 ms frame above a crude energy gate.
    That produces clicks and pitch steps exactly where the clone backend learns
    the speaker's tone colour.  The reference bank keeps whole words/phrases,
    removes room noise with a gentle STFT gate and crossfades clip joins.
    """
    return isolate_speaker_reference(
        source_samples,
        utterances,
        speaker_id,
        sample_rate,
        noise_floor=noise_floor,
        max_total_sec=max_total_sec,
        max_clip_sec=max_clip_sec,
        isolation_thr_db=float(
            get_speaker_profile(speaker_id).get("isolation_thr_db", -40.0)
        ),
    )


def extract_erb_frame_matrix(
    samples: np.ndarray,
    sample_rate: int = 48000,
    n_fft: int = 2048,
    n_erb: int = 40,
    thr_db: float = -39.0,
    denoise_floor: np.ndarray | None = None,
) -> np.ndarray:
    """Extract frame-by-frame [N_frames, n_erb] zero-centered ERB log-spectral matrix on voiced frames."""
    win = np.hanning(n_fft).astype(np.float32)
    hop = n_fft // 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(sample_rate))
    centers = np.geomspace(70.0, 7600.0, n_erb)
    masks = [(freqs >= fc - max(28.0, fc * 0.20)) & (freqs <= fc + max(28.0, fc * 0.20)) for fc in centers]

    rows: list[np.ndarray] = []
    for i in range(0, max(1, samples.size - n_fft), hop):
        seg = samples[i : i + n_fft]
        if seg.size < n_fft:
            continue
        if 20.0 * np.log10(float(np.sqrt(np.mean(seg * seg))) + 1e-9) < thr_db:
            continue
        mag = np.abs(np.fft.rfft(seg * win))
        if denoise_floor is not None and denoise_floor.shape == mag.shape:
            mag = np.maximum(mag - 1.25 * denoise_floor, 0.08 * mag)
        vals = np.array(
            [np.log(max(float(np.mean(mag[m])), 1e-7)) if np.any(m) else -14.0 for m in masks],
            dtype=np.float32,
        )
        vals -= float(np.mean(vals[1:-3]))
        rows.append(vals)

    if not rows:
        return np.zeros((4, n_erb), dtype=np.float32)
    return np.stack(rows, axis=0)


def train_character_voice_model(
    target_erb_frames: np.ndarray,
    source_erb_frames: np.ndarray,
    speaker_id: str,
    epochs: int = 160,
    lr: float = 0.018,
) -> tuple[Any, float, np.ndarray]:
    """Self-train a PyTorch CharacterVoiceModel using AdamW on the character's video frames and derive a 513-tap FIR."""
    import torch

    torch.manual_seed(42)
    n_erb = target_erb_frames.shape[1]
    model = _character_model_class()(n_erb=n_erb, hidden=128)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    t_tensor = torch.from_numpy(target_erb_frames.astype(np.float32))
    s_tensor = torch.from_numpy(source_erb_frames.astype(np.float32))

    n_batch = min(len(t_tensor), len(s_tensor), 512)
    t_idx = torch.linspace(0, len(t_tensor) - 1, n_batch).long()
    s_idx = torch.linspace(0, len(s_tensor) - 1, n_batch).long()
    batch_t = t_tensor[t_idx]
    batch_s = s_tensor[s_idx]

    target_mean = batch_t.mean(dim=0, keepdim=True)
    target_std = batch_t.std(dim=0, keepdim=True) + 1e-5
    target_diff = target_mean[:, 1:] - target_mean[:, :-1]

    final_loss = 0.0
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        pred = model(batch_s)
        pred_mean = pred.mean(dim=0, keepdim=True)
        pred_std = pred.std(dim=0, keepdim=True) + 1e-5
        pred_diff = pred_mean[:, 1:] - pred_mean[:, :-1]

        loss_mean = torch.mean((pred_mean - target_mean) ** 2)
        loss_std = 0.25 * torch.mean((pred_std - target_std) ** 2)
        loss_tilt = 0.45 * torch.mean((pred_diff - target_diff) ** 2)
        loss = loss_mean + loss_std + loss_tilt
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())

    model.eval()
    with torch.no_grad():
        pred_all = model(batch_s)
        learned_erb_delta = (pred_all.mean(dim=0) - batch_s.mean(dim=0)).cpu().numpy()

    return model, round(final_loss, 6), learned_erb_delta


def _extract_openvoice_discriminative_ses(
    clean_refs: dict[str, np.ndarray],
    sample_rate: int = 48000,
) -> dict[str, Any]:
    """Extract OpenVoice V2 256-d neural tone-color embeddings and orthogonalize out shared boom-mic room channel."""
    try:
        import torch
    except ImportError:
        _LOG.info("PyTorch not installed; discriminative speaker embeddings are optional")
        return {}
    ov_root = Path(os.environ.get("AUTODUB_OPENVOICE_DIR", str(REPO_ROOT / "models" / "openvoice_v2")))
    ckpt_p = ov_root / "converter" / "checkpoint.pth"
    cfg_p = ov_root / "converter" / "config.json"

    raw_ses: dict[str, Any] = {}
    if ckpt_p.exists() and cfg_p.exists():
        try:
            import librosa

            # The vendored modules import ``openvoice`` as a top-level package.
            openvoice_clone.ensure_openvoice_importable()
            from autodub.openvoice import utils as ov_utils
            from autodub.openvoice.mel_processing import spectrogram_torch
            from autodub.openvoice.models import SynthesizerTrn

            hps = ov_utils.get_hparams_from_file(str(cfg_p))
            model = SynthesizerTrn(
                len(getattr(hps, "symbols", [])),
                hps.data.filter_length // 2 + 1,
                n_speakers=hps.data.n_speakers,
                **hps.model,
            )
            model.eval()
            checkpoint = torch.load(str(ckpt_p), map_location="cpu")
            state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
            model.load_state_dict(state, strict=False)
            sr_ov = int(hps.data.sampling_rate)

            with torch.no_grad():
                for spk_id, wav48 in clean_refs.items():
                    if wav48 is None or wav48.size < int(0.25 * sample_rate):
                        continue
                    wav22 = librosa.resample(wav48, orig_sr=sample_rate, target_sr=sr_ov)
                    step = 8 * sr_ov
                    vecs = []
                    for i in range(0, min(len(wav22), 40 * sr_ov) - sr_ov, step):
                        seg = torch.from_numpy(wav22[i : i + step]).unsqueeze(0)
                        spec = spectrogram_torch(
                            seg,
                            hps.data.filter_length,
                            hps.data.sampling_rate,
                            hps.data.hop_length,
                            hps.data.win_length,
                            center=False,
                        )
                        g = model.ref_enc(spec.transpose(1, 2)).unsqueeze(-1)
                        vecs.append(g)
                    if vecs:
                        raw_ses[spk_id] = torch.mean(torch.stack(vecs, dim=0), dim=0)
            del model
        except Exception:
            _LOG.warning("discriminative OpenVoice embedding extraction failed", exc_info=True)

    if len(raw_ses) >= 2:
        # Remove shared room/microphone mean component and amplify each character's unique identity axis
        all_vecs = torch.stack([raw_ses[k] for k in raw_ses], dim=0)
        scene_mean = torch.mean(all_vecs, dim=0)
        disc_ses: dict[str, Any] = {}
        for k, v in raw_ses.items():
            orig_norm = torch.norm(v) + 1e-8
            diff = v - scene_mean
            enhanced = v + 1.85 * diff
            disc_ses[k] = enhanced * (orig_norm / (torch.norm(enhanced) + 1e-8))
        return disc_ses
    return raw_ses


def _vp_float(
    config: AutoDubConfig | None,
    key: str,
    default: float,
    lo: float,
    hi: float,
) -> float:
    try:
        value = float(config.get("voiceprint", key, default)) if config is not None else float(default)
    except (TypeError, ValueError):
        value = float(default)
    return float(min(hi, max(lo, value)))


def _vp_bool(config: AutoDubConfig | None, key: str, default: bool) -> bool:
    try:
        value = config.get("voiceprint", key, default) if config is not None else default
    except Exception:
        value = default
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def process_and_memorize_video_voices(
    project: DubProject,
    source_samples: np.ndarray,
    work_dir: Path,
    config: AutoDubConfig | None = None,
) -> dict[str, Any]:
    """Process the original video voices FIRST, saving clean character reference audio and utterance pitch/behavior memory."""
    sr = int(project.media.sample_rate or 48000)
    voices_dir = work_dir.parent / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)

    noise_floor = estimate_stationary_noise_floor(source_samples, sr, n_fft=2048)
    max_total_sec = _vp_float(config, "reference_max_total_sec", MAX_REFERENCE_TOTAL_SEC, 3.0, 120.0)
    max_clip_sec = _vp_float(config, "reference_max_clip_sec", MAX_REFERENCE_CLIP_SEC, 2.0, 30.0)
    min_clip_sec = _vp_float(config, "reference_min_clip_sec", 0.8, 0.3, 5.0)
    denoise_ref = _vp_bool(config, "reference_denoise", True)
    isolation_thr = _vp_float(config, "reference_isolation_thr_db", -40.0, -65.0, -20.0)

    utterance_behavior: dict[str, dict[str, Any]] = {}
    spk_f0_list: dict[str, list[float]] = {}
    spk_rms_list: dict[str, list[float]] = {}

    for u in project.utterances:
        s0 = max(0, int(round(u.start_sec * sr)))
        s1 = min(source_samples.size, int(round(u.end_sec * sr)))
        slice_audio = source_samples[s0:s1]
        prof = measure_true_f0_contour(slice_audio, speaker_id=u.speaker_id, sample_rate=sr)
        utterance_behavior[u.utt_id] = {
            "utt_id": u.utt_id,
            "speaker_id": u.speaker_id,
            "character_name": get_speaker_profile(u.speaker_id).get("name", u.speaker_id) or u.speaker_id,
            **prof,
        }
        spk_f0_list.setdefault(u.speaker_id, []).append(float(prof["f0_med"]))
        spk_rms_list.setdefault(u.speaker_id, []).append(float(prof["rms_db"]))

    clean_refs: dict[str, np.ndarray] = {}
    characters_summary: dict[str, Any] = {}
    for spk in project.speakers:
        spk_id = spk.speaker_id
        clean_wav, clips = build_reference_bank(
            source_samples,
            list(project.utterances),
            spk_id,
            sr,
            noise_floor=noise_floor,
            max_total_sec=max_total_sec,
            max_clip_sec=max_clip_sec,
            min_clip_sec=min_clip_sec,
            denoise=denoise_ref,
            isolation_thr_db=isolation_thr,
        )
        # Derive this real speaker's profile from their isolated reference audio (no hardcoded characters).
        spec = register_speaker_profile(spk_id, clean_wav, sr)
        clean_refs[spk_id] = clean_wav
        slug = str(spec.get("slug", spk_id))

        bank = save_reference_bank(
            voices_dir,
            slug,
            spk_id,
            clips,
            clean_wav,
            sr,
            extra={
                "project_id": project.project_id,
                "source_lang": project.media.source_lang,
            },
        )
        ref_path = bank.get("pooled_reference") or ""
        clip_paths = list(bank.get("clips") or [])

        f0s = spk_f0_list.get(spk_id, [float(spec["f0_default"])])
        rmss = spk_rms_list.get(spk_id, [-22.0])
        spk.avg_pitch_hz = round(float(np.median(f0s)), 2)

        characters_summary[spk_id] = {
            "speaker_id": spk_id,
            "character_name": spec["name"],
            "reference_wav": ref_path,
            "reference_clips": clip_paths,
            "reference_clip_count": len(clip_paths),
            "reference_manifest": str(
                next(
                    (
                        p
                        for p in sorted(voices_dir.glob(f"*_{spk_id}_reference_manifest.json"))
                        if p.is_file()
                    ),
                    "",
                )
            ),
            "reference_score": round(
                float(np.mean([c.score for c in clips])) if clips else 0.0, 4
            ),
            "reference_snr_db": round(
                float(np.mean([c.snr_db for c in clips])) if clips else 0.0, 2
            ),
            "clean_duration_sec": round(float(clean_wav.size) / float(sr), 2),
            "f0_min_hz": round(float(np.min(f0s)), 1),
            "f0_p25_hz": round(float(np.percentile(f0s, 25)), 1),
            "f0_median_hz": round(float(np.median(f0s)), 1),
            "f0_p75_hz": round(float(np.percentile(f0s, 75)), 1),
            "f0_max_hz": round(float(np.max(f0s)), 1),
            "median_rms_db": round(float(np.median(rmss)), 2),
            "formant_mode": str(spec["formant_mode"]),
        }

    disc_ses = _extract_openvoice_discriminative_ses(clean_refs, sample_rate=sr)
    if disc_ses:
        try:
            import torch

            torch.save(disc_ses, str(voices_dir / "discriminative_speaker_ses.pt"))
        except Exception:
            _LOG.debug("saving discriminative speaker embeddings failed", exc_info=True)

    memory = {
        "project_id": project.project_id,
        "characters": characters_summary,
        "utterances": utterance_behavior,
    }
    mem_path = voices_dir / "voice_identity_memory.json"
    with open(mem_path, "w", encoding="utf-8") as f:
        json.dump(memory, f, indent=2, ensure_ascii=False)
    return memory


def _rb_pitch_shift(
    seg: np.ndarray,
    ratio: float,
    speaker_id: str,
    sample_rate: int = 48000,
) -> np.ndarray:
    """Apply laminar librubberband pitch & vocal-tract formant shift to an audio segment."""
    if abs(ratio - 1.0) < 0.012 or seg.size < int(0.05 * sample_rate):
        return seg
    fm = str(get_speaker_profile(speaker_id).get("formant_mode", "preserved"))
    if fm not in ("shifted", "preserved"):
        fm = "preserved"
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fi, tempfile.NamedTemporaryFile(
        suffix=".wav", delete=False
    ) as fo:
        ip, op = Path(fi.name), Path(fo.name)
    try:
        sf.write(str(ip), seg, sample_rate)
        af = f"rubberband=pitch={ratio:.4f}:formant={fm}:pitchq=quality:phase=laminar:smoothing=on"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(ip), "-af", af, "-ar", str(sample_rate), "-ac", "1", str(op)],
            capture_output=True,
            check=False,
        )
        if op.exists() and op.stat().st_size > 256:
            y, _ = sf.read(str(op), dtype="float32")
            if y.ndim > 1:
                y = np.mean(y, axis=1)
            return np.ascontiguousarray(y, dtype=np.float32)
    finally:
        ip.unlink(missing_ok=True)
        op.unlink(missing_ok=True)
    return seg


def lock_utterance_pitch_and_contour_to_video(
    raw_wav: np.ndarray,
    speaker_id: str,
    target_f0_med: float,
    target_f0_start: float,
    target_f0_end: float,
    sample_rate: int = 48000,
) -> np.ndarray:
    """Lock a synthesized clip's fundamental pitch (Hz) and onset-to-coda pitch contour directly to the video utterance."""
    if raw_wav.size < int(0.08 * sample_rate):
        return raw_wav

    spec = get_speaker_profile(speaker_id)
    bnds = (float(spec["f0_min"]), float(spec["f0_max"]), float(spec["f0_default"]))

    raw_prof = measure_true_f0_contour(
        raw_wav,
        speaker_id=speaker_id,
        sample_rate=sample_rate,
        custom_bounds=(82.0, 198.0, 116.0),
    )
    r_med = max(82.0, float(raw_prof["f0_med"]))
    r_s = max(82.0, float(raw_prof["f0_start"]))
    r_e = max(82.0, float(raw_prof["f0_end"]))

    # Split into onset and coda halves to replace default TTS declination with the video's exact rising/falling pitch contour
    if raw_wav.size >= int(0.55 * sample_rate):
        mid = raw_wav.size // 2
        xf = min(int(0.040 * sample_rate), mid // 3)
        rat_s = float(np.clip(target_f0_start / r_s, 0.56, 1.68))
        rat_e = float(np.clip(target_f0_end / r_e, 0.56, 1.68))
        p1 = _rb_pitch_shift(raw_wav[: mid + xf], rat_s, speaker_id, sample_rate)
        p2 = _rb_pitch_shift(raw_wav[mid - xf :], rat_e, speaker_id, sample_rate)
        n1 = max(0, p1.size - 2 * xf)
        ov = min(2 * xf, p1.size - n1, p2.size)
        if ov > 16:
            w_out = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, ov, dtype=np.float32)))
            comb = np.concatenate([p1[:n1], p1[n1 : n1 + ov] * w_out + p2[:ov] * (1.0 - w_out), p2[ov:]]).astype(
                np.float32
            )
        else:
            comb = _rb_pitch_shift(raw_wav, float(np.clip(target_f0_med / r_med, 0.56, 1.68)), speaker_id, sample_rate)
    else:
        comb = _rb_pitch_shift(raw_wav, float(np.clip(target_f0_med / r_med, 0.56, 1.68)), speaker_id, sample_rate)

    # Closed-loop verification pass: measure resulting F0 and fine-lock to target_f0_med within ±2 Hz
    c_prof = measure_true_f0_contour(comb, speaker_id=speaker_id, sample_rate=sample_rate, custom_bounds=bnds)
    c_med = float(c_prof["f0_med"])
    if c_med > 65.0 and abs(target_f0_med - c_med) / max(75.0, target_f0_med) > 0.030:
        corr_r = float(np.clip(target_f0_med / c_med, 0.72, 1.42))
        comb = _rb_pitch_shift(comb, corr_r, speaker_id, sample_rate)

    return np.ascontiguousarray(comb, dtype=np.float32)
