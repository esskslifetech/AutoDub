"""Golden regression tests for v1 14-language support and timeline lock invariants."""

from __future__ import annotations

from pathlib import Path

from autodub.core.config import AutoDubConfig
from autodub.core.contracts import FitStrategy
from autodub.core.pipeline import PipelineExecutor
from autodub.stages.translate import generate_translation_candidates
from autodub.utils.lang import SUPPORTED_V1_LANGS
from autodub.utils.media import generate_demo_video

REQUIRES_NATIVE_CPP = True


def test_all_14_v1_languages_translation_and_config() -> None:
    cfg = AutoDubConfig.load()
    assert len(SUPPORTED_V1_LANGS) == 14
    for lang in SUPPORTED_V1_LANGS:
        meta = cfg.language_info(lang)
        assert "script" in meta
        assert "espeak_voice" in meta
        cands = generate_translation_candidates("I don't think that's a good idea.", lang)
        assert len(cands) >= 3
        assert all(bool(c.strip()) for c in cands)


def test_golden_timeline_lock_invariants(tmp_path: Path, consented_registry) -> None:
    video_p = tmp_path / "golden_in.mp4"
    generate_demo_video(video_p, duration_sec=6.0)

    executor = PipelineExecutor(config=AutoDubConfig.load(profile="fast"), registry=consented_registry)
    proj, _ = executor.run(
        input_media=video_p,
        target_langs=["hi", "es", "fr", "de"],
        output_dir=tmp_path / "golden_out",
        source_lang="en",
    )

    utt_map = {u.utt_id: u for u in proj.utterances}
    for track in proj.tracks:
        # Honest identity cosine is reported on a 0..1 scale (no MOS mapping).
        assert -1.0 <= track.qc.identity_cosine <= 1.0
        assert track.qc.identity_cosine == track.qc.speaker_similarity
        assert track.qc.wpm_deviation >= 0.0
        for seg in track.segments:
            src_u = utt_map[seg.utt_id]
            start_drift_ms = abs(seg.start_sec - src_u.start_sec) * 1000.0
            end_drift_ms = abs(seg.end_sec - src_u.end_sec) * 1000.0
            assert start_drift_ms <= 40.0
            if int(seg.fit_strategy) != FitStrategy.FIT_OVERFLOW:
                assert end_drift_ms <= 40.0
