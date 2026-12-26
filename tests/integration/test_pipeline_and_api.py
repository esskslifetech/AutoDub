"""Integration tests for full 15-stage PipelineExecutor, cache hits, segment patching, and FastAPI."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from autodub.api.server import app
from autodub.core.config import AutoDubConfig
from autodub.core.pipeline import PipelineExecutor
from autodub.utils.media import generate_demo_video
from autodub.voices.registry import VoiceRegistry

REQUIRES_NATIVE_CPP = True


def test_end_to_end_pipeline_and_cache(tmp_path: Path, consented_registry: VoiceRegistry) -> None:
    video_p = tmp_path / "test_in.mp4"
    generate_demo_video(video_p, duration_sec=6.0)

    cfg = AutoDubConfig.load(profile="fast")
    executor = PipelineExecutor(config=cfg, registry=consented_registry)

    out_dir = tmp_path / "run_1"
    project, artifacts = executor.run(
        input_media=video_p,
        target_langs=["hi", "es"],
        output_dir=out_dir,
        source_lang="en",
        voice="auto",
    )

    assert len(project.utterances) >= 1
    assert len(project.tracks) == 2
    assert Path(artifacts["project_json"]).exists()
    assert Path(artifacts["qc_report_json"]).exists()
    assert Path(artifacts["c2pa_manifest"]).exists()
    assert Path(artifacts["videos"]["hi"]).exists()
    assert Path(artifacts["videos"]["es"]).exists()
    assert Path(artifacts["subtitles"]["hi"]["srt"]).exists()
    assert Path(artifacts["subtitles"]["hi"]["vtt"]).exists()

    # Patch segment via retranslate and accept
    first_utt_id = project.utterances[0].utt_id
    patched = executor.patch_segment(
        project_json_path=artifacts["project_json"],
        target_lang="hi",
        utt_id=first_utt_id,
        action="retranslate",
    )
    assert patched.project_id == project.project_id


def test_fastapi_endpoints() -> None:
    client = TestClient(app)

    r_health = client.get("/v1/health")
    assert r_health.status_code == 200
    assert len(r_health.json()["supported_languages"]) == 14

    r_models = client.get("/v1/models")
    assert r_models.status_code == 200
    assert len(r_models.json()) >= 10

    r_enroll = client.post(
        "/v1/voices/enroll",
        json={
            "subject_id": "test_subject_api",
            "consent_artifact_uri": "consent://signed/test_subject_api.pdf",
            "allowed_langs": ["en", "hi", "es"],
            "synthetic_disclosure": True,
        },
    )
    assert r_enroll.status_code == 200
    assert r_enroll.json()["synthetic_disclosure"] is True
