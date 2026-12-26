#!/usr/bin/env bash
# Confirm cloning ran in the new dub + verify each speaker's register matches their own reference audio.
set -uo pipefail
source /root/autodub-venv/bin/activate

python - <<'PY'
import json, os, warnings
import numpy as np
warnings.filterwarnings("ignore")
import librosa
from autodub.voices.character_trainer import measure_true_f0_contour

NEW = "/root/autodub/demo_output/ov_clone_run"
LEDGER = os.path.join(NEW, "work", "prosody_ledger.json")
t = json.load(open(LEDGER)).get("telemetry", {})
print("=== prosody telemetry (new run) ===")
for k in ("cloned", "fir_applied", "trained", "loudness", "failures", "passthrough", "elapsed_sec"):
    print(f"  {k:12} = {t.get(k)}")

qc = json.load(open(os.path.join(NEW, "qc_report.json")))
hi = qc["tracks"]["hi"]
print("=== QC ===")
for k in ("status", "sync_drift_ms", "within_40ms_bar", "speaker_similarity_mos", "wpm_deviation_pct", "review_flags", "total_segments"):
    print(f"  {k:22} = {hi.get(k, qc.get(k))}")

# Ground-truth register of each real speaker, measured on their isolated reference audio.
mem = json.load(open(os.path.join(NEW, "voices", "voice_identity_memory.json")))
print("=== per-speaker reference register (ground truth from their own video audio) ===")
for sid, c in mem["characters"].items():
    rp = c["reference_wav"]
    if os.path.exists(rp):
        y, sr = librosa.load(rp, sr=None, mono=True)
        prof = measure_true_f0_contour(np.asarray(y, dtype=np.float32), speaker_id=sid, sample_rate=int(sr))
        print(f"  {sid}: memory f0_med={c['f0_median_hz']:6.1f}Hz  re-measured f0_med={float(prof['f0_med']):6.1f}Hz  dur={y.size/sr:.1f}s")
PY
