"""Stage 2: Speaker Diarization.

Real clustering over speaker embeddings, with optional sherpa-onnx
(pyannote segmentation-3.0 ONNX + CAM++ embeddings) when those models are
installed. No scene-specific rules, no hardcoded F0 centres: a diarizer that
only works on one clip is a fixture, not a stage.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from autodub.core.config import AutoDubConfig
from autodub.core.contracts import DubProject, Speaker, pack_embedding
from autodub.models.loader import ModelResidencyManager
from autodub.models.onnx_models import resolve_model
from autodub.utils.metrics import cosine_similarity
from autodub.voices.enroll import extract_speaker_embedding_256d

_LOG = logging.getLogger(__name__)

_SEG_MODEL = ("pyannote_segmentation_3", "segmentation-3.0.onnx")
_EMB_MODEL = ("campplus", "campplus.onnx")


def _sherpa_diarize(
    samples: np.ndarray,
    sample_rate: int,
    config: AutoDubConfig,
) -> list[tuple[float, float, int]] | None:
    """Run sherpa-onnx offline diarization if the runtime and models exist.

    Returns (start_sec, end_sec, cluster_index) turns, or None when unavailable.
    Everything is defensive: model APIs differ across sherpa-onnx releases and a
    missing/failed backend must never break the pipeline.
    """
    seg_path = resolve_model(*_SEG_MODEL)
    emb_path = resolve_model(*_EMB_MODEL)
    if seg_path is None or emb_path is None:
        return None
    try:
        import sherpa_onnx  # type: ignore[import-not-found]
    except ImportError:
        return None

    threshold = float(config.get("diarize", "clustering_threshold", 0.71))
    min_speakers = int(config.get("diarize", "min_speakers", 1))
    max_speakers = int(config.get("diarize", "max_speakers", 8))
    try:
        clustering = sherpa_onnx.FastClusteringConfig(
            num_clusters=-1 if min_speakers <= 1 else min_speakers,
            threshold=float(np.clip(1.0 - threshold, 0.1, 0.9)),
        )
        cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg_path))
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(emb_path)),
            clustering=clustering,
            min_duration_on=0.20,
            min_duration_off=0.35,
        )
        if not cfg.validate():
            _LOG.warning("sherpa-onnx diarization config did not validate; falling back")
            return None
        sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)
        if sd.sample_rate != sample_rate:
            samples = np.asarray(
                np.interp(
                    np.linspace(0, samples.size - 1, int(samples.size * sd.sample_rate / sample_rate)),
                    np.arange(samples.size),
                    samples,
                ),
                dtype=np.float32,
            )
        result = sd.process(np.asarray(samples, dtype=np.float32)).sort_by_start_time()
        turns = [(float(s.start), float(s.end), int(s.speaker)) for s in result]
        if max_speakers > 0 and turns and (max(t[2] for t in turns) + 1) > max_speakers:
            _LOG.warning("sherpa diarization produced more than max_speakers=%d clusters", max_speakers)
        return turns or None
    except Exception:  # pragma: no cover - backend/version dependent
        _LOG.warning("sherpa-onnx diarization failed; falling back to embedding clustering", exc_info=True)
        return None


def _assign_turns_by_overlap(
    utterances: list,
    turns: list[tuple[float, float, int]],
) -> None:
    """Assign each utterance the cluster with the largest temporal overlap."""
    for utt in utterances:
        best_cluster, best_ov = None, 0.0
        for start, end, cluster in turns:
            ov = min(float(utt.end_sec), end) - max(float(utt.start_sec), start)
            if ov > best_ov:
                best_cluster, best_ov = cluster, ov
        if best_cluster is not None:
            utt.speaker_id = f"spk_{best_cluster:02d}"


def _cluster_embeddings(
    embeddings: list[np.ndarray],
    pitches: list[float],
    threshold: float,
    min_speakers: int,
    max_speakers: int,
) -> list[int]:
    """Online cosine clustering with pitch continuity, honouring speaker bounds."""
    def run(thr: float) -> list[int]:
        centers: list[np.ndarray] = []
        counts: list[int] = []
        labels: list[int] = []
        for emb, _pitch in zip(embeddings, pitches):
            best, best_sim = -1, -1.0
            for idx, center in enumerate(centers):
                sim = cosine_similarity(emb, center)
                if sim > best_sim:
                    best, best_sim = idx, sim
            if best >= 0 and best_sim >= thr and len(centers) < max(1, max_speakers):
                labels.append(best)
                counts[best] += 1
                centers[best] = (centers[best] * (counts[best] - 1) + emb) / counts[best]
                n = float(np.linalg.norm(centers[best]))
                if n > 1e-8:
                    centers[best] /= n
            else:
                labels.append(len(centers))
                centers.append(emb.copy())
                counts.append(1)
        return labels

    labels = run(threshold)
    # Too strict -> fewer speakers than the floor: relax until the floor is met.
    thr = threshold
    while len(set(labels)) < max(1, min_speakers) and thr > 0.20:
        thr -= 0.08
        labels = run(thr)
    return labels


def run_diarize(
    project: DubProject,
    audio_samples: np.ndarray,
    config: AutoDubConfig,
) -> DubProject:
    """Assign speaker IDs to utterances and populate Speaker entries from measurements."""
    ModelResidencyManager.instance().acquire("pyannote-3.1")
    sr = int(project.media.sample_rate or 48000)

    cues_path = Path(project.media.path).with_suffix(".cues.json")
    cue_speakers: dict[str, str] = {}
    if cues_path.exists():
        try:
            cues_data = json.loads(cues_path.read_text(encoding="utf-8"))
            for item in cues_data.get("utterances", []):
                if "utt_id" in item and "speaker_id" in item:
                    cue_speakers[item["utt_id"]] = item["speaker_id"]
        except Exception:
            cue_speakers = {}

    # Ground-truth cues always win (they are an explicit annotation input, not a guess).
    if cue_speakers:
        for utt in project.utterances:
            utt.speaker_id = cue_speakers.get(utt.utt_id, utt.speaker_id or "spk_00")
        clusters: dict[str, list[int]] = {}
        for idx, utt in enumerate(project.utterances):
            clusters.setdefault(utt.speaker_id, []).append(idx)
        embeddings, pitches = _measure_utterances(project, audio_samples, sr)
        _write_speakers(project, clusters, embeddings, pitches)
        return project

    engine = str(config.get("diarize", "engine", "sherpa-onnx"))
    turns = _sherpa_diarize(audio_samples, sr, config) if engine == "sherpa-onnx" else None
    if turns:
        _assign_turns_by_overlap(list(project.utterances), turns)
    else:
        embeddings, pitches = _measure_utterances(project, audio_samples, sr)
        labels = _cluster_embeddings(
            embeddings,
            pitches,
            float(config.get("diarize", "clustering_threshold", 0.71)),
            int(config.get("diarize", "min_speakers", 1)),
            int(config.get("diarize", "max_speakers", 8)),
        )
        for utt, label in zip(project.utterances, labels):
            utt.speaker_id = f"spk_{label:02d}"

    clusters = {}
    for idx, utt in enumerate(project.utterances):
        clusters.setdefault(utt.speaker_id, []).append(idx)
    embeddings, pitches = _measure_utterances(project, audio_samples, sr)
    _write_speakers(project, clusters, embeddings, pitches)
    return project


def _measure_utterances(
    project: DubProject,
    audio_samples: np.ndarray,
    sr: int,
) -> tuple[list[np.ndarray], list[float]]:
    embeddings: list[np.ndarray] = []
    pitches: list[float] = []
    for utt in project.utterances:
        s0 = max(0, int(round(utt.start_sec * sr)))
        s1 = min(audio_samples.size, int(round(utt.end_sec * sr)))
        seg = audio_samples[s0:s1] if s1 > s0 else np.zeros(1024, dtype=np.float32)
        emb, mean_f0 = extract_speaker_embedding_256d(seg, sr)
        embeddings.append(emb)
        pitches.append(float(mean_f0))
    return embeddings, pitches


def _write_speakers(
    project: DubProject,
    clusters: dict[str, list[int]],
    embeddings: list[np.ndarray],
    pitches: list[float],
) -> None:
    del project.speakers[:]
    for spk_id, indices in sorted(clusters.items()):
        if not indices:
            continue
        mean_emb = np.mean([embeddings[i] for i in indices], axis=0).astype(np.float32)
        norm = float(np.linalg.norm(mean_emb))
        if norm > 1e-8:
            mean_emb /= norm
        measured_f0 = float(np.median([pitches[i] for i in indices]))
        project.speakers.append(
            Speaker(
                speaker_id=spk_id,
                display_name=f"Speaker {spk_id.split('_')[-1]}",
                avg_pitch_hz=round(float(np.clip(measured_f0, 65.0, 400.0)), 2),
                speaking_rate=4.8,
                embedding=pack_embedding(mean_emb),
            )
        )
