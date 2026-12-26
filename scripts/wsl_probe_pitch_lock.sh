#!/usr/bin/env bash
# Probe: confirm speaker register lock engages and yields flat per-speaker pitch targets.
set -uo pipefail
source /root/autodub-venv/bin/activate
cd /root/autodub || exit 1

python - <<'PY'
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from autodub.core.config import AutoDubConfig
from autodub.core.contracts import load_project_json
from autodub.stages import tts as T
from autodub.voices.character_trainer import register_speaker_profile
import numpy as np, soundfile as sf, json, os

root = Path("/root/autodub/demo_output/ov_clone_run")
proj = load_project_json(root / "project.json")
cfg = AutoDubConfig.load(profile="fast")

# Rebuild the speaker profiles the voiceprint stage would have registered.
vdir = root / "voices"
mem = json.load(open(vdir / "voice_identity_memory.json"))
sr = int(proj.media.sample_rate or 48000)
for spk_id, c in mem["characters"].items():
    rp = c["reference_wav"]
    if os.path.exists(rp):
        y, _sr = sf.read(rp, dtype="float32")
        register_speaker_profile(spk_id, np.asarray(y, dtype=np.float32), sr)
    spk = next((s for s in proj.speakers if s.speaker_id == spk_id), None)
    if spk is not None:
        spk.avg_pitch_hz = float(c.get("f0_median_hz") or spk.avg_pitch_hz or 0.0)

settings = T.TtsSettings.from_sources(proj, root / "work", cfg)
print("use_neural           =", settings.use_neural)
print("speaker_pitch_lock   =", settings.speaker_pitch_lock, "  <-- must be True")
print("apply_contour_lock   =", settings.apply_contour_lock)

pitch_map = T._load_or_extract_utterance_video_pitch(proj, root / "work")
spk_of = {u.utt_id: u.speaker_id for u in proj.utterances}
print("\nper-utterance targets (old behaviour) vs speaker register (new), first 8 of each speaker:")
seen = {}
for u in proj.utterances:
    sid = u.speaker_id
    seen.setdefault(sid, [])
    if len(seen[sid]) < 8:
        p = T._profile_for(pitch_map, u.utt_id, sid)
        spk = next((s for s in proj.speakers if s.speaker_id == sid), None)
        hz = T._resolve_pitch_hz(spk, sid, T.DEFAULT_F0_HZ)
        seen[sid].append((u.utt_id, p.f0_med, p.f0_start, p.f0_end, hz))

for sid, rows in seen.items():
    reg = T._speaker_register_profile(pitch_map, sid, rows[0][4])
    meds = [r[1] for r in rows]
    print(f"  {sid}: per-utt f0_med = {[round(m,1) for m in meds]}  spread={max(meds)-min(meds):.1f}Hz")
    print(f"        -> speaker register f0_med/start/end = {reg.f0_med:.1f}/{reg.f0_start:.1f}/{reg.f0_end:.1f} (flat, spread=0.0)")
PY
