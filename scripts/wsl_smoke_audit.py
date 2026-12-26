"""Fresh WSL pipeline smoke test (run under WSL, Python 3.10)."""
from __future__ import annotations

import json
import os
import pathlib
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Isolated passport store + signing secret so the run does not touch the repo
# config; a consented "auto" speaker is registered before the pipeline starts.
_TEST_DIR = pathlib.Path(tempfile.mkdtemp(prefix="autodub-smoke-"))
os.environ.setdefault("AUTODUB_PASSPORT_SECRET", "smoke-secret")
os.environ["AUTODUB_PASSPORT_STORE"] = str(_TEST_DIR / "voice_passports.json")


def _enroll_auto() -> None:
    import numpy as np

    from autodub.core.contracts import Speaker, VoicePassport, pack_embedding
    from autodub.voices.registry import VoiceRegistry

    registry = VoiceRegistry()
    if registry.get_speaker("auto") is not None:
        return
    now = int(time.time())
    passport = VoicePassport(
        passport_id="vp_smoke_auto",
        subject_id="auto",
        consent_artifact_uri="consent://signed/smoke_auto.pdf",
        consent_unix=now - 60,
        expires_unix=now + 86400,
        allowed_langs=["*"],
        allowed_uses=["dubbing"],
        synthetic_disclosure=True,
    )
    registry.register(
        Speaker(
            speaker_id="spk_auto",
            display_name="Smoke Auto",
            avg_pitch_hz=165.0,
            speaking_rate=4.8,
            embedding=pack_embedding(np.ones(256, dtype=np.float32)),
            passport=passport,
        )
    )


def main() -> None:
    _enroll_auto()
    from autodub.core.config import AutoDubConfig
    from autodub.core.pipeline import PipelineExecutor

    cfg = AutoDubConfig.load(profile="fast")
    ex = PipelineExecutor(config=cfg)
    out = ROOT / "demo_output" / "wsl_audit2"
    p, arts = ex.run(
        input_media=str(ROOT / "demo_output" / "input_demo.mp4"),
        target_langs=["hi", "es"],
        source_lang="en",
        voice="auto",
        output_dir=out,
    )
    qc = json.loads((out / "qc_report.json").read_text())
    ts = json.loads((out / "truescore.json").read_text())
    ll = json.loads((out / "liplock.json").read_text())
    print("STATUS", qc["status"], "needs_review", qc["needs_review"], "run", p.run.status)
    print("RTF", qc["total_rtf"], "rtf_target_met", qc["rtf_target_met"])
    print("BUDGET", qc["sync_budget_ms"], "CAPV", qc.get("sync_cap_violations"))
    print("TRUESCORE", json.dumps(ts))
    print("LIPLOCK", json.dumps({k: ll[k] for k in ("measured", "method", "sync_mode")}))
    for k, v in qc["tracks"].items():
        print(
            k,
            {
                "drift": v["sync_drift_ms"],
                "wtd": v["lip_weighted_drift_ms"],
                "perc": v["perceptual_sync"],
                "id": v["identity_cosine"],
                "dnsmos": v["dnsmos_ovrl"],
                "cer": v["roundtrip_cer"],
                "proxy_gone": "identity_proxy" not in v,
            },
        )


if __name__ == "__main__":
    main()
