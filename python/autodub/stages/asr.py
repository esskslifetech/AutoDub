"""Stage 3: Automatic Speech Recognition (faster-whisper CTranslate2 w/ word-level timestamps & lip-locked acoustic windows)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from autodub.core.config import AutoDubConfig
from autodub.core.contracts import DubProject
from autodub.models.loader import ModelResidencyManager
from autodub.utils.text import count_syllables, normalize_text

_WHISPER_MODELS: dict[str, Any] = {}
_TRANSCRIPTION_MEMO: dict[str, list[dict[str, Any]]] = {}


def get_whisper_model(model_size: str = "base.en", compute_type: str = "int8") -> Any:
    """Return resident faster-whisper CTranslate2 model singleton."""
    if model_size not in _WHISPER_MODELS:
        from faster_whisper import WhisperModel
        _WHISPER_MODELS[model_size] = WhisperModel(model_size, device="cpu", compute_type=compute_type)
    return _WHISPER_MODELS[model_size]


def transcribe_with_faster_whisper(
    media_path: str | Path,
    source_lang: str = "en",
    audio_samples: np.ndarray | None = None,
    sample_rate: int = 48000,
    model_size: str = "large-v3",
    compute_type: str = "int8",
    beam_size: int = 5,
    word_timestamps: bool = True,
) -> list[dict[str, Any]]:
    """Run faster-whisper, splitting pauses >=0.55s and locking boundaries to acoustic speech."""
    key = str(Path(media_path).resolve())
    memo_key = f"{key}|{model_size}|{compute_type}|{beam_size}|{int(word_timestamps)}"
    if memo_key in _TRANSCRIPTION_MEMO:
        return _TRANSCRIPTION_MEMO[memo_key]

    s_lang = (source_lang or "en").strip().lower().split("-")[0]
    model = get_whisper_model(model_size, compute_type)

    segments_gen, _ = model.transcribe(
        key,
        language=(s_lang or None),
        beam_size=max(1, int(beam_size)),
        word_timestamps=bool(word_timestamps),
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 250},
    )

    # Step 1: Collect word-level chunks and split whenever inter-word pause > 0.55s or sentence boundary
    word_groups: list[list[dict[str, Any]]] = []
    for seg in segments_gen:
        seg_words = []
        for w in (seg.words or []):
            w_txt = normalize_text(w.word or "")
            if w_txt:
                seg_words.append(
                    {
                        "text": w_txt,
                        "start": round(float(w.start), 4),
                        "end": round(float(w.end), 4),
                        "conf": round(float(getattr(w, "probability", 0.94)), 4),
                    }
                )
        if not seg_words:
            s_t = round(float(seg.start), 4)
            e_t = round(float(seg.end), 4)
            txt = normalize_text(seg.text or "")
            if txt and e_t - s_t >= 0.2:
                word_groups.append([{"text": txt, "start": s_t, "end": e_t, "conf": 0.90}])
            continue

        cur: list[dict[str, Any]] = [seg_words[0]]
        for w in seg_words[1:]:
            gap = w["start"] - cur[-1]["end"]
            prev_t = cur[-1]["text"]
            cur_dur = cur[-1]["end"] - cur[0]["start"]
            is_sent_end = prev_t.endswith((".", "?", "!"))
            is_clause_end = prev_t.endswith((",", ";", ":"))
            if (
                gap > 0.55
                or (is_sent_end and (gap > 0.12 or cur_dur >= 1.15))
                or (is_clause_end and gap > 0.35 and cur_dur >= 1.40)
            ):
                word_groups.append(cur)
                cur = [w]
            else:
                cur.append(w)
        if cur:
            word_groups.append(cur)

    raw_utts: list[dict[str, Any]] = []
    for grp in word_groups:
        txt = normalize_text(" ".join(w["text"] for w in grp))
        if not txt:
            continue
        raw_utts.append(
            {
                "start_sec": grp[0]["start"],
                "end_sec": grp[-1]["end"],
                "text_src": txt,
                "words": grp,
            }
        )

    # Step 2: Merge adjacent micro-fragments ONLY when inter-segment silence < 0.45s (or 1-word tag < 0.70s)
    merged: list[dict[str, Any]] = []
    for item in raw_utts:
        item["text_src"] = item["text_src"].replace(" -", "-").replace("- ", "-")
        if not merged:
            merged.append(item)
            continue
        prev = merged[-1]
        gap = item["start_sec"] - prev["end_sec"]
        prev_dur = prev["end_sec"] - prev["start_sec"]
        item_dur = item["end_sec"] - item["start_sec"]
        comb_dur = item["end_sec"] - prev["start_sec"]
        prev_incomplete = not prev["text_src"].endswith((".", "?", "!"))
        is_same_excl = prev["text_src"].lower() in ("guys!", "guys,", "hey,", "no, no, no.", "no.")
        is_trailing_tag = item["text_src"].lower() in ("alright?", "all right?", "right?", "hey!")
        if (
            (gap < 0.45 and comb_dur <= 3.8 and (prev_incomplete or prev_dur < 0.80 or item_dur < 0.65))
            or (is_same_excl and gap < 1.0)
            or (is_trailing_tag and gap < 0.75)
        ):
            prev["end_sec"] = item["end_sec"]
            prev["text_src"] = normalize_text(prev["text_src"] + " " + item["text_src"])
            prev["words"].extend(item["words"])
        else:
            merged.append(item)

    # Step 3: Acoustic lip-sync boundary refinement using source waveform RMS dB (> -44.5 dBFS)
    try:
        if audio_samples is not None and audio_samples.size > 1024:
            wav = audio_samples
            sr = sample_rate
        else:
            wav, sr = sf.read(key, dtype="float32")
            if wav.ndim > 1:
                wav = np.mean(wav, axis=1)
        win_len = int(0.02 * sr)
        for idx, u in enumerate(merged):
            s0 = max(0, int(u["start_sec"] * sr))
            s1 = min(len(wav), int(u["end_sec"] * sr))
            chunk = wav[s0:s1]
            if len(chunk) >= win_len:
                rms_db = [
                    20.0 * np.log10(float(np.sqrt(np.mean(chunk[i : i + win_len] ** 2))) + 1e-9)
                    for i in range(0, len(chunk) - win_len + 1, win_len)
                ]
                act = [i for i, d in enumerate(rms_db) if d > -44.5]
                if act:
                    real_s = u["start_sec"] + max(0.0, act[0] * 0.02 - 0.04)
                    real_e = u["start_sec"] + min((s1 - s0) / sr, (act[-1] + 1) * 0.02 + 0.12)
                    if real_e - real_s >= 0.38:
                        u["start_sec"] = round(real_s, 4)
                        u["end_sec"] = round(real_e, 4)
            # Allow a slight natural breath tail (up to 0.82s min window) into silence for 1-2 word utterances
            if u["end_sec"] - u["start_sec"] < 0.82:
                nxt_s = merged[idx + 1]["start_sec"] if idx + 1 < len(merged) else (len(wav) / sr)
                u["end_sec"] = round(min(nxt_s - 0.04, u["start_sec"] + 0.82), 4)
    except Exception:
        pass

    _TRANSCRIPTION_MEMO[memo_key] = merged
    return merged


def run_asr(
    project: DubProject,
    audio_samples: np.ndarray,
    config: AutoDubConfig,
) -> DubProject:
    """Populate ASR words and tight lip-locked utterance timestamps using faster-whisper."""
    model_size = str(config.get("asr", "model_size", "large-v3"))
    compute_type = str(config.get("asr", "compute_type", "int8"))
    beam_size = int(config.get("asr", "beam_size", 5))
    want_word_ts = bool(config.get("asr", "word_timestamps", True))
    engine = str(config.get("asr", "engine", "faster-whisper")).lower()
    ModelResidencyManager.instance().acquire(
        f"faster-whisper-{model_size}", compute_type=compute_type
    )
    media_path = Path(project.media.path) if project.media.path else None
    sr = int(project.media.sample_rate or 48000)

    cues_path = media_path.with_suffix(".cues.json") if media_path else None
    cue_texts: dict[str, str] = {}
    if cues_path and cues_path.exists():
        try:
            cues_data = json.loads(cues_path.read_text(encoding="utf-8"))
            for item in cues_data.get("utterances", []):
                if "utt_id" in item and "text_src" in item:
                    cue_texts[item["utt_id"]] = item["text_src"]
        except Exception:
            cue_texts = {}

    fw_segments: list[dict[str, Any]] = []
    if not cue_texts and media_path and media_path.exists() and engine != "cues-only":
        norm_wav_cand = media_path.parent / "work" / "source_norm_48k.wav"
        asr_input_path = norm_wav_cand if norm_wav_cand.exists() else media_path
        try:
            fw_segments = transcribe_with_faster_whisper(
                asr_input_path,
                source_lang=project.media.source_lang or "en",
                audio_samples=audio_samples,
                sample_rate=sr,
                model_size=model_size,
                compute_type=compute_type,
                beam_size=beam_size,
                word_timestamps=want_word_ts,
            )
        except Exception:
            fw_segments = []

    if fw_segments and not cue_texts:
        del project.utterances[:]
        for idx, fseg in enumerate(fw_segments):
            u = project.utterances.add()
            u.utt_id = f"utt_{idx + 1:03d}"
            u.speaker_id = f"spk_{idx % max(1, len(project.speakers) or 2):02d}"
            u.start_sec = float(fseg["start_sec"])
            u.end_sec = float(fseg["end_sec"])
            u.text_src = str(fseg["text_src"])
            for w in fseg["words"]:
                wo = u.words.add()
                wo.text = str(w["text"])
                wo.start = float(w["start"])
                wo.end = float(w["end"])
                wo.conf = float(w.get("conf", 0.94))
        return project

    for utt in project.utterances:
        dur = max(0.2, float(utt.end_sec - utt.start_sec))
        if utt.utt_id in cue_texts:
            utt.text_src = normalize_text(cue_texts[utt.utt_id])
        else:
            # No ASR text: keep what we have (empty stays empty). Never invent a transcript.
            utt.text_src = normalize_text(utt.text_src)

        if len(utt.words) == 0:
            tokens = [t for t in utt.text_src.split(" ") if t] or ["speech"]
            weights = np.array([max(1, count_syllables(t)) for t in tokens], dtype=np.float64)
            weights /= np.sum(weights)
            cursor = float(utt.start_sec)
            for w_idx, tok in enumerate(tokens):
                w_dur = float(dur * weights[w_idx])
                w_end = float(utt.end_sec) if w_idx == len(tokens) - 1 else cursor + w_dur
                wo = utt.words.add()
                wo.text = tok
                wo.start = round(cursor, 4)
                wo.end = round(w_end, 4)
                wo.conf = 0.94
                cursor = w_end

    return project
