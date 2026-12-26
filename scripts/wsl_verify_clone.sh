#!/usr/bin/env bash
# Verify OpenVoice cloning actually ran (telemetry.cloned>0, per-speaker refs, no failures).
set -uo pipefail
source /root/autodub-venv/bin/activate
OUT=/root/autodub/demo_output/ov_clone_run
echo "=== prosody telemetry ==="
python - "$OUT/work/prosody_ledger.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
t = d.get("telemetry", d)
for k in ("cloned", "clone_attempts", "clone_rejected", "clone_failed", "clone_similarity", "fir_applied", "fir_identity", "trained", "ckpt_hits", "f0_transferred", "loudness", "failures", "passthrough", "elapsed_sec"):
    print(f"  {k:18} = {t.get(k)}")
PY
echo "=== per-speaker reference clips ==="
ls -la "$OUT"/voices/*_ref[0-9][0-9].wav 2>/dev/null || echo "  (no individual clips)"
ls -la "$OUT"/voices/*_reference.wav 2>/dev/null || echo "  (no pooled reference)"
echo "=== clone failures logged ==="
grep -acE "OpenVoice clone failed" /root/ov_run.log
echo "=== stage 9 completion line ==="
grep -aE "Stage 9 prosody complete" /root/ov_run.log | tail -2
echo "=== distinct synthesizer voices ==="
python - "$OUT/voices/voice_identity_memory.json" <<'PY'
import json, sys, os
p = sys.argv[1]
if not os.path.exists(p):
    print("  (no memory json)"); raise SystemExit
m = json.load(open(p))
chars = m.get("characters", {})
print(f"  num speakers = {len(chars)}")
for sid, c in chars.items():
    print(f"   {sid}: name={c.get('character_name')!r} f0_med={c.get('f0_median_hz')} "
          f"clips={c.get('reference_clip_count')} score={c.get('reference_score')} "
          f"snr={c.get('reference_snr_db')} ref={os.path.basename(c.get('reference_wav',''))}")
PY
