"""Job Queue & Live Progress Broadcaster (thread pool + disk persistence + WebSocket fan-out)."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from autodub.core.config import REPO_ROOT, AutoDubConfig
from autodub.core.contracts import load_project_json, project_to_dict
from autodub.core.pipeline import PipelineExecutor
from autodub.utils.media import generate_demo_video

DEFAULT_JOBS_DIR = REPO_ROOT / "demo_output"


@dataclass
class JobState:
    job_id: str
    project_id: str
    status: str = "queued"
    stage: str = "queued"
    progress: float = 0.0
    rtf: float = 0.0
    message: str = "Job queued"
    input_path: str = ""
    source_lang: str = "en"
    target_langs: list[str] = field(default_factory=lambda: ["hi", "es", "ja"])
    voice: str = "auto"
    quality: str = "fast"
    output_dir: str = ""
    created_unix: int = field(default_factory=lambda: int(time.time()))
    artifacts: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    overrides: dict[str, Any] = field(default_factory=dict)


class JobQueueManager:
    """Thread-safe job queue with WebSocket progress fan-out and disk persistence."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        self.base_dir = Path(base_dir) if base_dir else DEFAULT_JOBS_DIR
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: dict[str, JobState] = {}
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = {}
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="autodub_job")
        self._store_file = self.base_dir / "jobs_store.json"
        self._load_persisted_jobs()

    def _load_persisted_jobs(self) -> None:
        if self._store_file.exists():
            try:
                with open(self._store_file, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                for jid, d in raw.items():
                    self._jobs[jid] = JobState(**d)
            except Exception:
                pass

    def _save_persisted_jobs(self) -> None:
        try:
            payload = {jid: asdict(st) for jid, st in self._jobs.items()}
            with open(self._store_file, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        except Exception:
            pass

    def submit_job(
        self,
        input_path: str | None = None,
        source_lang: str = "en",
        target_langs: list[str] | None = None,
        voice: str = "auto",
        quality: str = "fast",
        output_dir: str | None = None,
        glossary: dict[str, str] | None = None,
        overrides: dict[str, Any] | None = None,
        run_sync: bool = False,
    ) -> JobState:
        job_id = f"job_{uuid.uuid4().hex[:8]}"
        project_id = f"proj_{job_id[4:]}"
        job_out_dir = Path(output_dir) if output_dir else (self.base_dir / job_id)
        job_out_dir.mkdir(parents=True, exist_ok=True)

        if not input_path:
            demo_mp4 = self.base_dir / "studio_demo_input.mp4"
            if not demo_mp4.exists():
                generate_demo_video(demo_mp4, duration_sec=12.0)
            resolved_input = str(demo_mp4)
        else:
            resolved_input = str(Path(input_path).resolve())

        st = JobState(
            job_id=job_id,
            project_id=project_id,
            status="queued",
            stage="queued",
            progress=0.0,
            input_path=resolved_input,
            source_lang=source_lang,
            target_langs=target_langs or ["hi", "es", "ja"],
            voice=voice,
            quality=quality,
            output_dir=str(job_out_dir.resolve()),
            overrides=dict(overrides or {}),
        )

        with self._lock:
            self._jobs[job_id] = st
            self._save_persisted_jobs()

        if run_sync:
            self._execute_job(job_id, glossary=glossary)
        else:
            self._executor.submit(self._execute_job, job_id, glossary)

        return self.get_job(job_id)  # type: ignore[return-value]

    def _broadcast(self, job_id: str, event: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers.get(job_id, []))
        for q in subs:
            try:
                q.put_nowait(event)
            except Exception:
                pass

    def _execute_job(self, job_id: str, glossary: dict[str, str] | None = None) -> None:
        st = self.get_job(job_id)
        if st is None:
            return

        def on_progress(ev: dict[str, Any]) -> None:
            with self._lock:
                st.stage = str(ev.get("stage", st.stage))
                st.progress = float(ev.get("progress", st.progress))
                st.message = str(ev.get("message", st.message))
                if "rtf" in ev:
                    st.rtf = float(ev["rtf"])
                if ev.get("stage") == "done":
                    st.status = str(ev.get("status", "completed"))
                else:
                    st.status = "running"
                st.events.append(ev)
                self._save_persisted_jobs()
            self._broadcast(job_id, ev)

        try:
            cfg = AutoDubConfig.load(profile=st.quality, overrides=st.overrides or None)
            pipe = PipelineExecutor(config=cfg)
            proj, artifacts = pipe.run(
                input_media=st.input_path,
                target_langs=st.target_langs,
                output_dir=st.output_dir,
                source_lang=st.source_lang,
                voice=st.voice,
                project_id=st.project_id,
                glossary=glossary,
                progress_cb=on_progress,
            )
            with self._lock:
                st.status = proj.run.status or "completed"
                st.stage = "done"
                st.progress = 1.0
                st.rtf = round(float(proj.run.total_rtf), 5)
                st.artifacts = artifacts
                self._save_persisted_jobs()
        except Exception as exc:
            with self._lock:
                st.status = "failed"
                st.stage = "error"
                st.message = str(exc)
                self._save_persisted_jobs()
            self._broadcast(
                job_id,
                {"stage": "error", "progress": st.progress, "status": "failed", "message": str(exc)},
            )

    def get_job(self, job_id: str) -> JobState | None:
        with self._lock:
            st = self._jobs.get(job_id)
            if st is None:
                # Try matching by project_id as well
                for cand in self._jobs.values():
                    if cand.project_id == job_id:
                        return cand
            return st

    def list_jobs(self) -> list[JobState]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda x: x.created_unix, reverse=True)

    def get_timeline_dict(self, job_or_project_id: str) -> dict[str, Any] | None:
        st = self.get_job(job_or_project_id)
        if st is not None:
            proj_file = Path(st.output_dir) / "project.json"
            if proj_file.exists():
                return project_to_dict(load_project_json(proj_file))
        # Also check if a direct directory exists under base_dir
        direct_proj = self.base_dir / job_or_project_id / "project.json"
        if direct_proj.exists():
            return project_to_dict(load_project_json(direct_proj))
        return None

    def subscribe(self, job_id: str) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        with self._lock:
            self._subscribers.setdefault(job_id, []).append(q)
        return q

    def unsubscribe(self, job_id: str, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            if job_id in self._subscribers and q in self._subscribers[job_id]:
                self._subscribers[job_id].remove(q)
