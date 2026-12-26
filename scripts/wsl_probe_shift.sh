#!/usr/bin/env bash
# Validate constant per-speaker pitch ratio (no per-clip chasing).
set -uo pipefail
source /root/autodub-venv/bin/activate
cd /root/autodub || exit 1

python - <<'PY'
import json, os, glob, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
import librosa, soundfile as sf
from autodub.stages import tts as T
from autodub.voices.character_trainer import register_speaker_profile

SR = 48000
NEW = "/root/autodub/demo_output/ov_clone_run"
proj = json.load(open(f"{NEW}/project.json"))
mem = json.load(open(f"{NEW}/voices/voice_identity_memory.json"))

for sid, c in mem["characters"].items():
    rp = c["reference_wav"]
    if os.path.exists(rp):
        y, sr = sf.read(rp, dtype="float32")
        register_speaker_profile(sid, np.asarray(y, dtype=np.float32), int(sr))

utt_spk = {u["utt_id"]: u.get("speaker_id", "?") for u in proj["utterances"]}
from autodub.core.config import AutoDubConfig
from autodub.core.contracts import load_project_json
_cfgobj = AutoDubConfig.load(profile="fast")
_proj_obj = load_project_json(f"{NEW}/project.json")
settings = T.TtsSettings.from_sources(_proj_obj, Path(f"{NEW}/work"), _cfgobj)
spk_objs = {}
for s in proj["speakers"]:
    class O: pass
    o = O(); o.speaker_id = s["speaker_id"]
    o.avg_pitch_hz = mem["characters"].get(s["speaker_id"], {}).get("f0_median_hz", 0.0)
    spk_objs[s["speaker_id"]] = o

class U: pass
utt_map = {}
for uid, sid in utt_spk.items():
    u = U(); u.speaker_id = sid; utt_map[uid] = u

# Build raw synth pool from cache
cache = f"{NEW}/work/neural_tts_cache"
synth = {}
for f in glob.glob(os.path.join(cache, "*.mp3")):
    parts = os.path.basename(f).split("_")
    uid = parts[2] + "_" + parts[3]
    raw, _ = librosa.load(f, sr=SR, mono=True)
    synth[("hi", uid)] = np.asarray(raw, dtype=np.float32)

ratios = T._compute_speaker_const_ratios(synth, utt_map, spk_objs, SR, settings.speaker_pitch_max_semitones)
print(f"=== settings: speaker_pitch_lock={settings.speaker_pitch_lock} max_semitones={settings.speaker_pitch_max_semitones} ===")
print("=== constant per-speaker ratio ===")
def med(y):
    t = librosa.yin(y, fmin=70, fmax=340, sr=SR, frame_length=4096, hop_length=512)
    return float(np.median(t))

carriers = {}
for sid in {u for u in utt_spk.values()}:
    ms = [med(c) for (l, uid), c in synth.items() if utt_spk.get(uid) == sid and c.size >= int(0.4 * SR)]
    if ms:
        carriers[sid] = float(np.median(ms))
for sid, r in sorted(ratios.items()):
    reg = mem["characters"].get(sid, {}).get("f0_median_hz", 135.0)
    print(f"  {sid}: video_register={reg:.1f}Hz raw_carrier(yin)={carriers.get(sid, float('nan')):.1f}Hz ratio={r:.3f} ({1200*np.log2(r):+.0f} cent)")
    # show resulting register for 5 clips (same ratio -> register tracks carrier naturally)
    errs = []
    for (lang, uid), clip in list(synth.items()):
        if utt_spk.get(uid) == sid and clip.size >= int(0.4*SR):
            out = T._ratio_pitch_shift(clip, r, SR)
            errs.append(med(out))
            if len(errs) >= 5: break
    print(f"      resulting clip medians: {[round(x,1) for x in errs]}")
PY
