"""Per-stage timing, RTF calculation, and telemetry reporting."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

from autodub.core.contracts import PipelineRun, StageTiming


@dataclass
class StageRecord:
    stage_name: str
    duration_ms: float
    rtf: float
    cache_hit: bool = False


@dataclass
class TelemetryTracker:
    run_id: str
    profile: str
    media_duration_sec: float = 1.0
    started_unix_ms: int = field(default_factory=lambda: int(time.time() * 1000))
    completed_unix_ms: int = 0
    stages: list[StageRecord] = field(default_factory=list)

    @contextmanager
    def measure_stage(self, stage_name: str, cache_hit: bool = False) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed_sec = time.perf_counter() - t0
            dur_ms = elapsed_sec * 1000.0
            denom = max(0.001, self.media_duration_sec)
            rtf = elapsed_sec / denom
            self.stages.append(
                StageRecord(
                    stage_name=stage_name,
                    duration_ms=dur_ms,
                    rtf=rtf,
                    cache_hit=cache_hit,
                )
            )

    def finish(self, status: str = "completed", c2pa_manifest_uri: str = "") -> PipelineRun:
        self.completed_unix_ms = int(time.time() * 1000)
        total_ms = sum(s.duration_ms for s in self.stages)
        total_rtf = (total_ms / 1000.0) / max(0.001, self.media_duration_sec)

        run_msg = PipelineRun(
            run_id=self.run_id,
            profile=self.profile,
            started_unix_ms=self.started_unix_ms,
            completed_unix_ms=self.completed_unix_ms,
            total_rtf=total_rtf,
            status=status,
            c2pa_manifest_uri=c2pa_manifest_uri,
        )
        for s in self.stages:
            run_msg.stages.append(
                StageTiming(
                    stage_name=s.stage_name,
                    duration_ms=s.duration_ms,
                    rtf=s.rtf,
                    cache_hit=s.cache_hit,
                )
            )
        return run_msg
