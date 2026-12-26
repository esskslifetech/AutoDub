"""Auto-Dub Command Line Interface (`autodub run`, `enroll`, `qc`, `serve`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from autodub.core.cache import gc_from_config
from autodub.core.config import REPO_ROOT, AutoDubConfig
from autodub.core.contracts import fit_strategy_label, load_project_json
from autodub.core.pipeline import PipelineExecutor
from autodub.stages.mux import generate_qc_summary
from autodub.voices.enroll import enroll_voice

app = typer.Typer(
    name="autodub",
    help="Auto-Dub v1.0 — Multi-language video dubbing with C++20 Timeline Lock DSP and VoicePassport consent.",
    add_completion=False,
)
console = Console()


@app.command("run")
def cli_run(
    input_media: str = typer.Argument(..., help="Input video/audio file or YouTube URL (e.g. input.mp4 or https://youtu.be/...)"),
    to: str = typer.Option("hi,es", "--to", "-t", help="Comma-separated target language codes (e.g. hi,es,ja)"),
    from_lang: str = typer.Option("en", "--from", "-f", help="Source language code (default: en)"),
    voice: str = typer.Option("auto", "--voice", "-v", help="Enrolled voice subject_id or 'auto'"),
    quality: str = typer.Option("fast", "--quality", "-q", help="Profile: fast | quality | realtime"),
    output_dir: Path = typer.Option(Path("demo_output/cli_run"), "--output", "-o", help="Output directory"),
) -> None:
    """Run the end-to-end Auto-Dub pipeline on an input video."""
    target_langs = [x.strip() for x in to.split(",") if x.strip()]
    cfg = AutoDubConfig.load(profile=quality)
    executor = PipelineExecutor(config=cfg)

    console.print(
        f"[bold cyan]Auto-Dub v1.0[/bold cyan] | Input: [bold]{input_media}[/bold] | "
        f"Targets: [green]{', '.join(target_langs)}[/green] | Profile: [yellow]{quality}[/yellow]"
    )

    def _on_progress(ev: dict) -> None:
        stage = ev.get("stage", "")
        pct = int(float(ev.get("progress", 0.0)) * 100)
        msg = ev.get("message", "")
        console.print(f"  [{pct:3d}%] [bold]{stage:<12}[/bold] {msg}")

    project, artifacts = executor.run(
        input_media=input_media,
        target_langs=target_langs,
        output_dir=output_dir,
        source_lang=from_lang,
        voice=voice,
        progress_cb=_on_progress,
    )

    table = Table(title=f"Auto-Dub Timeline Lock Summary ({project.project_id})")
    table.add_column("Lang", style="cyan", justify="center")
    table.add_column("Utt ID", style="white")
    table.add_column("Window (s)", justify="right")
    table.add_column("Synth (s)", justify="right")
    table.add_column("Strategy", style="magenta")
    table.add_column("Fit Ratio", justify="right")
    table.add_column("Target Translation", style="green")

    for track in project.tracks:
        for seg in track.segments:
            win_str = f"{seg.start_sec:.2f}-{seg.end_sec:.2f}"
            table.add_row(
                track.target_lang.upper(),
                seg.utt_id,
                win_str,
                f"{seg.synth_duration_sec:.2f}s",
                fit_strategy_label(int(seg.fit_strategy)),
                f"{seg.fit_ratio:.3f}",
                seg.text_tgt,
            )

    console.print(table)
    console.print(
        f"[bold green]Completed![/bold green] Total RTF: [bold]{project.run.total_rtf:.4f}[/bold] | "
        f"Status: [bold]{project.run.status}[/bold] | Project JSON: [underline]{artifacts['project_json']}[/underline]"
    )


@app.command("enroll")
def cli_enroll(
    subject: str = typer.Option(..., "--subject", "-s", help="Subject identifier (e.g. alice)"),
    audio: Path = typer.Option(..., "--audio", "-a", help="Reference audio WAV file"),
    consent: str = typer.Option(..., "--consent", "-c", help="Signed consent artifact path or URI"),
    langs: Optional[str] = typer.Option(None, "--langs", help="Comma-separated allowed language codes"),
) -> None:
    """Enroll a speaker's voiceprint with a mandatory signed VoicePassport consent record."""
    allowed_langs = [x.strip() for x in langs.split(",") if x.strip()] if langs else None
    spk = enroll_voice(
        subject_id=subject,
        audio_path=audio,
        consent_artifact=consent,
        allowed_langs=allowed_langs,
        synthetic_disclosure=True,
    )
    vp = spk.passport
    console.print("[bold green]VoicePassport Enrolled Successfully![/bold green]")
    console.print_json(
        data={
            "passport_id": vp.passport_id,
            "subject_id": vp.subject_id,
            "speaker_id": spk.speaker_id,
            "avg_pitch_hz": round(float(spk.avg_pitch_hz), 2),
            "consent_artifact_uri": vp.consent_artifact_uri,
            "watermark_payload": vp.watermark_payload,
            "synthetic_disclosure": bool(vp.synthetic_disclosure),
        }
    )


@app.command("qc")
def cli_qc(
    project_file: Path = typer.Argument(..., help="Path to project.json or project.pb"),
    report: bool = typer.Option(True, "--report/--no-report", help="Print detailed QC report"),
    quality: str = typer.Option("fast", "--quality", "-q", help="Profile for config (quality bars, sync budget)"),
) -> None:
    """Evaluate quality bars (perceptual sync budget 40/120/250 ms, measured identity cosine, L5 overflow)."""
    project = load_project_json(project_file)
    cfg = AutoDubConfig.load(profile=quality)
    target_rtf = float(cfg.get("quality_bars", "target_rtf", 0.08))
    sync_tol = float(cfg.get("quality_bars", "timeline_lock_tolerance_ms", 40.0))
    liplock_enabled = bool(cfg.get("liplock", "enabled", True))
    sync_mode = str(cfg.get("liplock", "sync_mode", "auto"))
    l5_threshold = float(cfg.get("quality_bars", "l5_overflow_review_threshold_ratio", 0.05))
    max_sync_drift = float(cfg.get("quality_bars", "max_sync_drift_ms", 100.0))
    summary = generate_qc_summary(
        project,
        target_rtf=target_rtf,
        sync_tolerance_ms=sync_tol,
        liplock_enabled=liplock_enabled,
        sync_mode=sync_mode,
        l5_threshold_ratio=l5_threshold,
        max_sync_drift_ms=max_sync_drift,
    )
    if report:
        console.print(f"[bold cyan]Auto-Dub Quality Control Report — {project.project_id}[/bold cyan]")
        console.print_json(data=summary)
    else:
        print(json.dumps(summary))


@app.command("serve")
def cli_serve(
    host: str = typer.Option("0.0.0.0", "--host", help="Bind host (default 0.0.0.0)"),
    port: int = typer.Option(8000, "--port", "-p", help="Bind port (default 8000)"),
) -> None:
    """Start the FastAPI REST + WebSocket Orchestrator and Web Review UI server."""
    console.print(f"[bold green]Starting Auto-Dub Server on http://{host}:{port}[/bold green]")
    uvicorn.run("autodub.api.server:app", host=host, port=port, log_level="info")


cache_app = typer.Typer(help="Artifact cache maintenance.")
app.add_typer(cache_app, name="cache")


@cache_app.command("gc")
def cli_cache_gc(
    quality: str = typer.Option("fast", "--quality", "-q", help="Profile whose cache budget to use"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Report what would be removed"),
) -> None:
    """Evict expired cache entries, then LRU until the size budget fits."""
    cfg = AutoDubConfig.load(profile=quality)
    result = gc_from_config(cfg, repo_root=REPO_ROOT, dry_run=dry_run)
    console.print_json(data=result.as_dict())


if __name__ == "__main__":
    app()
