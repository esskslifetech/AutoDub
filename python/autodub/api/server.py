"""FastAPI REST + WebSocket Server for Auto-Dub Orchestrator & Web Review Studio."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from autodub import __version__, cpp
from autodub.api.jobs import JobQueueManager
from autodub.api.schemas import (
    AbxVoteRequest,
    CreateJobRequest,
    EnrollVoiceRequest,
    JobStatusResponse,
    TimelinePatchRequest,
    VoicePassportResponse,
)
from autodub.core.config import REPO_ROOT, AutoDubConfig
from autodub.core.contracts import project_to_dict
from autodub.core.errors import AutoDubError
from autodub.core.pipeline import PipelineExecutor
from autodub.models.registry import list_model_cards
from autodub.utils.media import synthesize_espeak_clip
from autodub.voices.enroll import enroll_voice
from autodub.voices.registry import VoiceRegistry

app = FastAPI(
    title="Auto-Dub Orchestrator & Timeline Lock Engine",
    version=__version__,
    description="Multi-language video dubbing with C++20 timeline lock DSP and VoicePassport consent.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

job_manager = JobQueueManager()
voice_registry = VoiceRegistry()


@app.get("/v1/health")
def get_health() -> dict[str, Any]:
    cfg = AutoDubConfig.load()
    return {
        "status": "ok",
        "version": __version__,
        "cpp_simd_isa": cpp.active_isa(),
        "supported_languages": cfg.supported_languages,
        "quality_bars": cfg.get("quality_bars"),
    }


@app.get("/v1/models")
def get_models() -> list[dict[str, Any]]:
    return list_model_cards()


@app.post("/v1/jobs", response_model=JobStatusResponse)
def create_job(req: CreateJobRequest) -> JobStatusResponse:
    overrides: dict[str, Any] = {}
    if req.register_dial is not None:
        overrides.setdefault("translate", {})["register"] = float(req.register_dial)
    if req.accent_dial is not None:
        overrides.setdefault("prosody", {})["openvoice_accent_flavour"] = float(
            req.accent_dial
        )
    st = job_manager.submit_job(
        input_path=req.input_path,
        source_lang=req.source_lang,
        target_langs=req.target_langs,
        voice=req.voice,
        quality=req.quality,
        output_dir=req.output_dir,
        glossary=req.glossary,
        overrides=overrides,
    )
    return JobStatusResponse(
        job_id=st.job_id,
        project_id=st.project_id,
        status=st.status,
        stage=st.stage,
        progress=st.progress,
        rtf=st.rtf,
        message=st.message,
        target_langs=st.target_langs,
        output_dir=st.output_dir,
        created_unix=st.created_unix,
        artifacts=st.artifacts,
    )


@app.get("/v1/jobs", response_model=list[JobStatusResponse])
def list_jobs() -> list[JobStatusResponse]:
    return [
        JobStatusResponse(
            job_id=st.job_id,
            project_id=st.project_id,
            status=st.status,
            stage=st.stage,
            progress=st.progress,
            rtf=st.rtf,
            message=st.message,
            target_langs=st.target_langs,
            output_dir=st.output_dir,
            created_unix=st.created_unix,
            artifacts=st.artifacts,
        )
        for st in job_manager.list_jobs()
    ]


@app.get("/v1/jobs/{job_id}", response_model=JobStatusResponse)
def get_job_status(job_id: str) -> JobStatusResponse:
    st = job_manager.get_job(job_id)
    if st is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return JobStatusResponse(
        job_id=st.job_id,
        project_id=st.project_id,
        status=st.status,
        stage=st.stage,
        progress=st.progress,
        rtf=st.rtf,
        message=st.message,
        target_langs=st.target_langs,
        output_dir=st.output_dir,
        created_unix=st.created_unix,
        artifacts=st.artifacts,
    )


@app.get("/v1/jobs/{job_id}/timeline")
def get_job_timeline(job_id: str) -> dict[str, Any]:
    timeline = job_manager.get_timeline_dict(job_id)
    if timeline is None:
        raise HTTPException(status_code=404, detail=f"Timeline for job '{job_id}' not found.")
    return timeline


@app.websocket("/v1/jobs/{job_id}/stream")
async def stream_job_progress(websocket: WebSocket, job_id: str) -> None:
    await websocket.accept()
    st = job_manager.get_job(job_id)
    if st is None:
        await websocket.send_json({"error": f"Job '{job_id}' not found"})
        await websocket.close()
        return

    # Replay past events first
    for ev in list(st.events):
        await websocket.send_json(ev)
    if st.status in ("completed", "needs_review", "failed"):
        await websocket.send_json(
            {"stage": "done", "progress": 1.0, "status": st.status, "rtf": st.rtf, "message": st.message}
        )
        await websocket.close()
        return

    q = job_manager.subscribe(job_id)
    try:
        while True:
            try:
                ev = await asyncio.wait_for(q.get(), timeout=15.0)
                await websocket.send_json(ev)
                if ev.get("stage") in ("done", "error"):
                    break
            except asyncio.TimeoutError:
                cur = job_manager.get_job(job_id)
                if cur and cur.status in ("completed", "needs_review", "failed"):
                    await websocket.send_json(
                        {"stage": "done", "progress": 1.0, "status": cur.status, "rtf": cur.rtf}
                    )
                    break
                await websocket.send_json({"stage": "heartbeat", "progress": cur.progress if cur else 0.0})
    except WebSocketDisconnect:
        pass
    finally:
        job_manager.unsubscribe(job_id, q)


@app.get("/v1/voices")
def get_enrolled_voices() -> list[dict[str, Any]]:
    voice_registry._load()
    return voice_registry.list_passports()


@app.post("/v1/voices/enroll", response_model=VoicePassportResponse)
def api_enroll_voice(req: EnrollVoiceRequest) -> VoicePassportResponse:
    try:
        audio_path = req.audio_path
        tmp_ref: Path | None = None
        if not audio_path or not Path(audio_path).exists():
            # Generate clean reference voice sample for enrollment if no local path provided
            tmp_ref = job_manager.base_dir / f"enroll_ref_{req.subject_id}.wav"
            samples = synthesize_espeak_clip(
                f"Hello, my name is {req.subject_id} and I consent to synthetic dubbing.",
                voice="en-us",
                pitch=54,
                speed_wpm=160,
                target_sr=48000,
            )
            cpp.write_audio_wav(str(tmp_ref), samples, 48000)
            audio_path = str(tmp_ref)

        spk = enroll_voice(
            subject_id=req.subject_id,
            audio_path=audio_path,
            consent_artifact=req.consent_artifact_uri,
            allowed_langs=req.allowed_langs,
            allowed_uses=req.allowed_uses,
            synthetic_disclosure=req.synthetic_disclosure,
            registry=voice_registry,
        )
        vp = spk.passport
        return VoicePassportResponse(
            passport_id=vp.passport_id,
            subject_id=vp.subject_id,
            speaker_id=spk.speaker_id,
            avg_pitch_hz=round(float(spk.avg_pitch_hz), 2),
            consent_artifact_uri=vp.consent_artifact_uri,
            consent_unix=int(vp.consent_unix),
            expires_unix=int(vp.expires_unix),
            allowed_langs=list(vp.allowed_langs),
            allowed_uses=list(vp.allowed_uses),
            watermark_payload=vp.watermark_payload,
            synthetic_disclosure=bool(vp.synthetic_disclosure),
        )
    except AutoDubError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/timeline/{job_or_project_id}/patch")
def patch_timeline_segment(job_or_project_id: str, req: TimelinePatchRequest) -> dict[str, Any]:
    st = job_manager.get_job(job_or_project_id)
    if st is not None:
        proj_path = Path(st.output_dir) / "project.json"
    else:
        proj_path = job_manager.base_dir / job_or_project_id / "project.json"

    if not proj_path.exists():
        raise HTTPException(status_code=404, detail=f"Project '{job_or_project_id}' not found.")

    try:
        pipe = PipelineExecutor(registry=voice_registry)
        updated_proj = pipe.patch_segment(
            project_json_path=proj_path,
            target_lang=req.target_lang,
            utt_id=req.utt_id,
            new_text_tgt=req.text_tgt,
            action=req.action,
            start_sec=req.start_sec,
            end_sec=req.end_sec,
        )
        if st is not None:
            st.status = updated_proj.run.status or "completed"
            job_manager._save_persisted_jobs()
        return project_to_dict(updated_proj)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/abx")
def submit_abx_vote(req: AbxVoteRequest) -> dict[str, Any]:
    """Append one blind ABX preference vote (the only source of human MOS)."""
    import json as _json
    import time as _time

    if req.choice not in ("A", "B", "tie", "X=A", "X=B"):
        raise HTTPException(status_code=400, detail="choice must be A, B, tie, X=A or X=B")
    path = job_manager.base_dir / "abx_votes.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "job_id": req.job_id,
        "target_lang": req.target_lang,
        "utt_id": req.utt_id,
        "choice": req.choice,
        "reference": req.reference,
        "rater": req.rater,
        "unix": int(_time.time()),
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(_json.dumps(row, ensure_ascii=False) + "\n")
    return {"ok": True, "votes_file": str(path), "vote": row}


@app.get("/v1/media/{job_id}/{rel_path:path}")
def serve_job_media(job_id: str, rel_path: str) -> FileResponse:
    st = job_manager.get_job(job_id)
    base = Path(st.output_dir) if st else (job_manager.base_dir / job_id)
    target = (base / rel_path).resolve()
    if not target.exists():
        # Check if requesting the source video
        if st and rel_path == "source.mp4" and Path(st.input_path).exists():
            return FileResponse(st.input_path)
        raise HTTPException(status_code=404, detail=f"Media file '{rel_path}' not found.")
    return FileResponse(target)


# Mount built React + Vite Web Review UI (saved in web/ui_bundle so it persists across snapshots)
UI_BUNDLE_DIR = REPO_ROOT / "web" / "ui_bundle"
if (UI_BUNDLE_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(UI_BUNDLE_DIR / "assets")), name="assets")


@app.get("/", response_class=HTMLResponse)
def serve_ui_root() -> HTMLResponse:
    idx = UI_BUNDLE_DIR / "index.html"
    if idx.exists():
        return HTMLResponse(idx.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Auto-Dub API Server Running</h1><p>Visit <a href='/docs'>/docs</a></p>")
