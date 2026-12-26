"""DAG PipelineExecutor with content-addressed caching, checkpointing, and live progress."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np

from autodub import cpp
from autodub.core.cache import gc_artifact_cache
from autodub.core.config import REPO_ROOT, AutoDubConfig
from autodub.core.errors import ConfigError
from autodub.models.loader import ModelResidencyManager, StageProcessPool
from autodub.models.registry import validate_license_profile
from autodub.core.contracts import (
    DubProject,
    FitStrategy,
    load_project_json,
    save_project_json,
)
from autodub.stages.align import run_align
from autodub.stages.asr import run_asr
from autodub.stages.diarize import run_diarize
from autodub.stages.director import SceneDirector
from autodub.stages.meaning_guard import MeaningGuard
from autodub.stages.ingest import run_ingest
from autodub.stages.length_fit import run_length_fit
from autodub.stages.liplock import run_liplock
from autodub.stages.mix import run_mix
from autodub.stages.qc import run_truescore
from autodub.stages.mux import run_mux
from autodub.stages.prosody import run_prosody
from autodub.stages.timelock import run_timelock
from autodub.stages.translate import generate_translation_candidates, run_translate
from autodub.stages.tts import run_tts, synthesize_segment_with_l2
from autodub.stages.vad import run_vad
from autodub.stages.voiceprint import run_voiceprint
from autodub.utils.lang import normalize_lang_code
from autodub.utils.telemetry import TelemetryTracker
from autodub.voices.registry import VoiceRegistry
from autodub.voices.safety import generate_c2pa_manifest

ProgressCallback = Callable[[dict[str, Any]], None]


CACHE_KEY_VERSION = "v2"
_HASH_CHUNK = 1 << 20


def compute_media_hash(media_path: str | Path) -> str:
    """Content hash over the *whole* file (streaming BLAKE3, SHA-256 fallback).

    The old size+head/tail hash could collide across different edits of the same
    container; a full streaming hash makes the cache content-addressed for real.
    Remote URLs are hashed by their normalized URL string.
    """
    s = str(media_path).strip()
    if s.startswith("http://") or s.startswith("https://") or s.startswith("youtu.be/"):
        return hashlib.sha256(s.encode("utf-8")).hexdigest()[:24]

    p = Path(media_path)
    try:
        import blake3  # type: ignore[import-not-found]

        hasher = blake3.blake3()
        algo = "b3"
    except ImportError:
        hasher = hashlib.sha256()
        algo = "s2"
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(_HASH_CHUNK), b""):
            hasher.update(chunk)
    return f"{algo}{hasher.hexdigest()[:22]}"


def compute_cache_key(
    media_path: str | Path,
    source_lang: str,
    config: AutoDubConfig,
    engine: str = "source_analysis",
) -> str:
    """Cache key = full content hash + engine + cache version + config digest."""
    cfg_digest = hashlib.sha256(
        json.dumps(config.data, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()[:8]
    return f"{compute_media_hash(media_path)}_{engine}_{CACHE_KEY_VERSION}_{source_lang}_{cfg_digest}"


class PipelineExecutor:
    """End-to-end Auto-Dub DAG orchestrator with content-addressed stage cache."""

    def __init__(
        self,
        config: AutoDubConfig | None = None,
        registry: VoiceRegistry | None = None,
    ) -> None:
        self.config = config or AutoDubConfig.load()
        self.registry = registry or VoiceRegistry()
        self.license_profile = str(
            self.config.get("project", "license_profile", "personal-research")
        )
        if self.license_profile not in ("personal-research", "commercial"):
            raise ConfigError(
                f"Unknown license profile '{self.license_profile}' "
                "(expected personal-research or commercial)"
            )
        configured_models = [
            str(self.config.get("tts", "default_engine", "")),
            str(self.config.get("translate", "engine", "")),
            str(self.config.get("mix", "stem_separator", "")),
        ]
        blocked = validate_license_profile(
            [m for m in configured_models if m], self.license_profile
        )
        if blocked:
            raise ConfigError(
                f"License profile '{self.license_profile}' forbids non-commercial weights: {blocked}"
            )
        self.governor = ModelResidencyManager.instance()
        self.governor.configure(
            budget_mb=int(self.config.get("execution", "memory_budget_mb", 4600))
        )
        self.max_parallel_segments = int(self.config.get("execution", "max_parallel_segments", 32))
        self.queue_max_size = int(self.config.get("execution", "queue_max_size", 64))
        self.stage_pool = StageProcessPool(max_workers=1)

    def _evict_models(self, stage: str) -> None:
        """Release every resident model between heavy stages (deterministic on 8 GB).

        Stage-level caches hold the real model objects, so clearing the residency
        registry alone would only forget about them. Drop both.
        """
        self.governor.evict_all()
        try:
            from autodub.stages import asr as _asr

            _asr._WHISPER_MODELS.clear()
        except Exception:
            pass

    def _emit(self, cb: ProgressCallback | None, payload: dict[str, Any]) -> None:
        if cb is not None:
            try:
                cb(payload)
            except Exception:
                pass

    def run(
        self,
        input_media: str | Path,
        target_langs: list[str],
        output_dir: str | Path,
        source_lang: str = "en",
        voice: str = "auto",
        project_id: str | None = None,
        glossary: dict[str, str] | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> tuple[DubProject, dict[str, Any]]:
        """Execute all 15 Auto-Dub pipeline stages on `input_media`."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        work_dir = out_dir / "work"
        work_dir.mkdir(parents=True, exist_ok=True)

        pid = project_id or f"proj_{uuid.uuid4().hex[:10]}"
        run_id = f"run_{uuid.uuid4().hex[:8]}"
        project = DubProject(project_id=pid)

        norm_langs = [normalize_lang_code(x) for x in target_langs if x.strip()]
        if not norm_langs:
            norm_langs = ["hi", "es"]

        media_hash = compute_cache_key(input_media, normalize_lang_code(source_lang), self.config)
        enable_cache = bool(self.config.get("execution", "enable_cache", True))
        cache_root = Path(self.config.get("execution", "cache_dir", ".autodub_cache"))
        if not cache_root.is_absolute():
            cache_root = REPO_ROOT / "demo_output" / cache_root
        cache_gc = None
        if enable_cache:
            # Keep the cache inside its disk budget before adding a new entry.
            cache_gc = gc_artifact_cache(
                cache_root,
                max_bytes=max(
                    0,
                    int(
                        float(self.config.get("execution", "cache_max_gb", 8.0)) * 1024**3
                    ),
                ),
                max_age_days=float(
                    self.config.get("execution", "cache_max_age_days", 14.0)
                ),
            )
        cache_dir = cache_root / media_hash
        cache_dir.mkdir(parents=True, exist_ok=True)

        tracker = TelemetryTracker(run_id=run_id, profile=self.config.profile)

        # Stage 0: Ingest
        self._emit(progress_cb, {"stage": "ingest", "progress": 0.05, "message": "Decoding to 48kHz PCM & -23 LUFS"})
        with tracker.measure_stage("00_ingest"):
            project, source_audio, norm_wav = run_ingest(
                project, input_media, work_dir, self.config, source_lang=source_lang
            )
            tracker.media_duration_sec = max(0.1, float(project.media.duration_sec))

        # Check content-addressed cache for source-side analysis (VAD + Diarize + ASR + Align)
        src_cache_file = cache_dir / f"source_analysis_{normalize_lang_code(source_lang)}.json"
        if enable_cache and src_cache_file.exists():
            cached_proj = load_project_json(src_cache_file)
            for st_name in ("01_vad", "02_diarize", "03_asr", "04_align"):
                with tracker.measure_stage(st_name, cache_hit=True):
                    pass
            del project.utterances[:]
            project.utterances.extend(cached_proj.utterances)
            del project.speakers[:]
            project.speakers.extend(cached_proj.speakers)
            project = run_diarize(project, source_audio, self.config)
            self._emit(progress_cb, {"stage": "align", "progress": 0.35, "message": "Loaded cached source ASR & phoneme alignment"})
        else:
            # Stage 1: VAD + C++ GapMap
            self._emit(progress_cb, {"stage": "vad", "progress": 0.12, "message": "Running Silero-VAD + C++ GapMap"})
            with tracker.measure_stage("01_vad"):
                project, _ = run_vad(project, source_audio, self.config)

            # Stage 2: Diarize
            self._emit(progress_cb, {"stage": "diarize", "progress": 0.20, "message": "Speaker diarization (pyannote 3.1)"})
            with tracker.measure_stage("02_diarize"):
                project = run_diarize(project, source_audio, self.config)

            # Stage 3: ASR
            self._emit(progress_cb, {"stage": "asr", "progress": 0.28, "message": "Transcribing with word timestamps"})
            with tracker.measure_stage("03_asr"):
                project = run_asr(project, source_audio, self.config)
                # Re-diarize on final ASR utterance boundaries and speaker turns
                project = run_diarize(project, source_audio, self.config)

            # Stage 4: Forced Alignment (Phoneme IPA timings)
            self._emit(progress_cb, {"stage": "align", "progress": 0.35, "message": "Forced phoneme alignment (MFA/espeak-ng)"})
            with tracker.measure_stage("04_align"):
                project = run_align(project, source_audio, self.config)

            if enable_cache:
                save_project_json(project, src_cache_file)

        self._evict_models("analysis")

        # Stage 5: Constrained Translation (SceneDirector + register + intents)
        self._emit(progress_cb, {"stage": "translate", "progress": 0.44, "message": f"Translating to {', '.join(norm_langs)}"})
        director = SceneDirector(self.config, glossary=glossary)
        with tracker.measure_stage("05_translate"):
            project, beam_cache = run_translate(
                project, norm_langs, self.config, glossary=glossary, director=director
            )
        director.export_bible(out_dir / "character_bible.json")

        # Stage 6: Length Fit (L1 meaning-gated duration re-decode)
        self._emit(progress_cb, {"stage": "length_fit", "progress": 0.52, "message": "L1 meaning-gated duration re-decode"})
        guard = MeaningGuard(self.config)
        with tracker.measure_stage("06_length_fit"):
            project, l1_flags = run_length_fit(
                project,
                self.config,
                beam_cache=beam_cache,
                meaning_guard=guard.accepts,
                work_dir=work_dir,
            )

        self._evict_models("translate")

        # Stage 7: Voiceprint & VoicePassport Consent Gate (process original video voices first)
        self._emit(progress_cb, {"stage": "voiceprint", "progress": 0.60, "message": "Processing original video voices & speaker identity memory"})
        with tracker.measure_stage("07_voiceprint"):
            project = run_voiceprint(
                project,
                self.config,
                voice_selection=voice,
                registry=self.registry,
                source_samples=source_audio,
                work_dir=work_dir,
            )

        # Stage 8: Multi-lingual Voice Clone TTS with L2 Phoneme Duration Control
        self._emit(progress_cb, {"stage": "tts", "progress": 0.70, "message": "Synthesizing cloned TTS locked to video pitch & contour"})
        with tracker.measure_stage("08_tts"):
            project, synth_buffers, l2_flags = run_tts(project, work_dir, self.config)

        # Stage 9: Self-Trained Character Voice Models & Prosody/Behavior Transfer
        self._emit(progress_cb, {"stage": "prosody", "progress": 0.78, "message": "Self-training character voice models & transferring video behavior"})
        with tracker.measure_stage("09_prosody"):
            project, transferred_buffers = run_prosody(project, source_audio, synth_buffers, self.config, work_dir=work_dir)

        self._evict_models("carrier+identity")

        # Stage 9b: LipLock visibility -> perceptual sync budget
        liplock_summary = run_liplock(project, self.config, pool=self.stage_pool)
        (out_dir / "liplock.json").write_text(json.dumps(liplock_summary, indent=2), encoding="utf-8")

        # Stage 10: Timeline Lock DSP (C++ TimelineFitter L1-L5 ladder)
        self._emit(progress_cb, {"stage": "timelock", "progress": 0.86, "message": "Executing C++ TimelineFitter L1-L5 ladder"})
        with tracker.measure_stage("10_timelock"):
            project, fitted_buffers, needs_review = run_timelock(
                project, transferred_buffers, l1_flags, l2_flags, work_dir, self.config
            )

        # Stages 11 & 12: Stem Separation + C++ Multitrack Mix Bus & AudioSeal Watermark
        self._emit(progress_cb, {"stage": "mix", "progress": 0.92, "message": "Mixing stems at -16 LUFS with ducking & AudioSeal watermark"})
        with tracker.measure_stage("11_12_mix"):
            project, mixed_wav_paths = run_mix(project, source_audio, fitted_buffers, work_dir, self.config)

        self._evict_models("stems+mix")

        # Stage 12b: TrueScore QC (honest metrics only)
        self._emit(progress_cb, {"stage": "qc", "progress": 0.94, "message": "Measuring TrueScore QC (identity, DNSMOS, round-trip)"})
        with tracker.measure_stage("12_qc"):
            truescore = run_truescore(project, fitted_buffers, self.config, source_samples=source_audio)
            (out_dir / "truescore.json").write_text(json.dumps(truescore, indent=2), encoding="utf-8")

        # Stage 14: Safety & C2PA Provenance Manifest
        attach_c2pa = bool(self.config.get("safety", "attach_c2pa_manifest", True))
        self._emit(progress_cb, {"stage": "safety", "progress": 0.96, "message": "Generating C2PA digital provenance manifest"})
        with tracker.measure_stage("14_safety"):
            c2pa_path = generate_c2pa_manifest(project, out_dir) if attach_c2pa else out_dir / "c2pa_manifest.json"

        # TrueScore sets project.run.status when a quality bar is failed; keep
        # that on top of the timelock review flags instead of overwriting it.
        status_str = "needs_review" if (
            needs_review or project.run.status == "needs_review" or truescore.get("needs_review")
        ) else "completed"
        project.run.CopyFrom(tracker.finish(status=status_str, c2pa_manifest_uri=str(c2pa_path)))

        # Stage 13: Mux Video + Subtitles + QC JSON
        self._emit(progress_cb, {"stage": "mux", "progress": 0.99, "message": "Muxing MP4 tracks & exporting SRT/VTT"})
        with tracker.measure_stage("13_mux"):
            artifacts = run_mux(project, mixed_wav_paths, out_dir, config=self.config)
            artifacts["c2pa_manifest"] = str(c2pa_path)
            artifacts["source_wav"] = str(norm_wav)
            if cache_gc is not None:
                artifacts["cache_gc"] = cache_gc.as_dict()

        self._emit(
            progress_cb,
            {
                "stage": "done",
                "progress": 1.0,
                "status": status_str,
                "rtf": round(float(project.run.total_rtf), 5),
                "message": f"Auto-Dub finished ({status_str})",
            },
        )
        return project, artifacts

    def patch_segment(
        self,
        project_json_path: str | Path,
        target_lang: str,
        utt_id: str,
        new_text_tgt: str | None = None,
        action: str = "resynth",  # "retranslate" | "resynth" | "accept"
        start_sec: float | None = None,
        end_sec: float | None = None,
    ) -> DubProject:
        """Edit a single segment's text/duration or accept L5 review flag, re-fitting and re-mixing."""
        proj_path = Path(project_json_path)
        out_dir = proj_path.parent
        work_dir = out_dir / "work"

        project = load_project_json(proj_path)
        lang = normalize_lang_code(target_lang)
        sr = int(project.media.sample_rate or 48000)

        utt = next((u for u in project.utterances if u.utt_id == utt_id), None)
        track = next((t for t in project.tracks if t.target_lang == lang), None)
        if utt is None or track is None:
            raise ValueError(f"Utterance '{utt_id}' or track '{lang}' not found in project.")
        seg = next((s for s in track.segments if s.utt_id == utt_id), None)
        if seg is None:
            raise ValueError(f"Segment '{utt_id}' not found in track '{lang}'.")

        if start_sec is not None:
            utt.start_sec = float(start_sec)
            seg.start_sec = float(start_sec)
        if end_sec is not None:
            utt.end_sec = float(end_sec)
            seg.end_sec = float(end_sec)

        if action == "accept":
            # Human reviewer accepted the segment; clear overflow flag
            if seg.fit_strategy == FitStrategy.FIT_OVERFLOW:
                seg.fit_strategy = FitStrategy.FIT_STRETCH
            track.qc.review_flags = sum(
                1 for s in track.segments if int(s.fit_strategy) == FitStrategy.FIT_OVERFLOW
            )
            track.qc.issues[:] = [
                iss for iss in track.qc.issues if utt_id not in iss and not iss.startswith("needs_review:")
            ]
            if all(t.qc.review_flags == 0 for t in project.tracks):
                project.run.status = "completed"
            save_project_json(project, proj_path)
            return project

        if action == "retranslate" and not new_text_tgt:
            cands = generate_translation_candidates(utt.text_src, lang)
            # Pick concise isometric candidate (index 2 or 1)
            seg.text_tgt = cands[2] if len(cands) > 2 else cands[-1]
            seg.fit_strategy = FitStrategy.FIT_TRANSLATE
        elif new_text_tgt:
            seg.text_tgt = new_text_tgt.strip()

        spk = next((s for s in project.speakers if s.speaker_id == utt.speaker_id), None)
        pitch_hz = float(spk.avg_pitch_hz if spk and spk.avg_pitch_hz > 50 else 160.0)
        win_sec = max(0.05, float(utt.end_sec - utt.start_sec))

        synth_clip, used_l2 = synthesize_segment_with_l2(
            text_tgt=seg.text_tgt,
            target_lang=lang,
            target_window_sec=win_sec,
            speaker_pitch_hz=pitch_hz,
            sample_rate=sr,
        )

        # Fit segment via C++ TimelineFitter
        speech_ivs = [
            cpp.SpeechInterval(u.utt_id, float(u.start_sec), float(u.end_sec))
            for u in project.utterances
        ]
        gap_map = cpp.GapMap(speech_ivs, float(project.media.duration_sec or 12.0), 120.0, 0.40)
        fitter = cpp.TimelineFitter()
        u_idx = next(i for i, u in enumerate(project.utterances) if u.utt_id == utt_id)

        fit_res = fitter.fit_segment(
            utt_id,
            u_idx,
            float(utt.start_sec),
            float(utt.end_sec),
            synth_clip,
            gap_map,
            action == "retranslate",
            used_l2,
        )

        seg_wav = work_dir / "segments" / lang / f"{utt_id}.wav"
        seg_wav.parent.mkdir(parents=True, exist_ok=True)
        cpp.write_audio_wav(str(seg_wav), fit_res.fitted_audio, sr)

        seg.start_sec = round(float(fit_res.locked_start_sec), 4)
        seg.end_sec = round(float(fit_res.locked_end_sec), 4)
        seg.synth_duration_sec = round(float(fit_res.synth_duration_sec), 4)
        seg.fit_strategy = int(fit_res.strategy)
        seg.fit_ratio = round(float(fit_res.fit_ratio), 4)
        seg.audio_path = str(seg_wav)

        # Recompute QC review flags for track
        track.qc.review_flags = sum(
            1 for s in track.segments if int(s.fit_strategy) == FitStrategy.FIT_OVERFLOW
        )
        if all(t.qc.review_flags == 0 for t in project.tracks):
            project.run.status = "completed"

        # Re-mix and re-mux track if source audio exists in work_dir
        norm_wav = work_dir / "source_norm_48k.wav"
        if norm_wav.exists():
            source_audio, _ = cpp.read_audio_wav(str(norm_wav))
            fitted_buffers: dict[tuple[str, str], np.ndarray] = {}
            for t in project.tracks:
                for s in t.segments:
                    if s.audio_path and Path(s.audio_path).exists():
                        buf, _ = cpp.read_audio_wav(s.audio_path)
                        fitted_buffers[(t.target_lang, s.utt_id)] = buf
            project, mixed_wavs = run_mix(project, source_audio, fitted_buffers, work_dir, self.config)
            run_mux(project, mixed_wavs, out_dir, config=self.config)
        else:
            save_project_json(project, proj_path)

        return project
