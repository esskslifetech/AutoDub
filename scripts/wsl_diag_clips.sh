#!/usr/bin/env bash
# Measure the FINAL synthesized clips (pure voice, no BGM) per speaker, run A vs run B.
set -uo pipefail
source /root/autodub-venv/bin/activate

python - <<'PY'
import json, os, warnings
import numpy as np
warnings.filterwarnings("ignore")
import librosa

SR, HOP = 48000, 512
NEW = "/root/autodub/demo_output/ov_clone_run"
OLD = "/root/autodub/demo_output/youtube_pyttU8uIwE0_hinglish2"

proj = json.load(open(f"{NEW}/project.json"))
spk_of = {u["utt_id"]: u.get("speaker_id", "?") for u in proj["utterances"]}

def rows(root):
    p = os.path.join(root, "work", "tts_ledger.json")
    if not os.path.exists(p):
        return {}
    d = json.load(open(p))
    out = {}
    for r in d.get("clips", []):
        uid = r.get("utt_id") or r.get("utt")
        if uid:
            out[uid] = r
    return out

print("=== tts_ledger clip row keys ===")
ra = rows(NEW)
if ra:
    k = next(iter(ra))
    print(" ", list(ra[k].keys()))
    print("  sample:", json.dumps(ra[k])[:300])

for root, label in ((OLD, "Run A (per-utterance pitch chase + splice)"), (NEW, "Run B (clone, no engine pitch guess)")):
    segdir = os.path.join(root, "work", "segments", "hi")
    if not os.path.isdir(segdir):
        print(f"[{label}] no segments dir: {segdir}")
        continue
    per = {}
    for uid, sid in spk_of.items():
        f = os.path.join(segdir, f"{uid}.wav")
        if not os.path.exists(f):
            continue
        y = librosa.load(f, sr=SR, mono=True)[0]
        if y.size < int(0.35 * SR):
            continue
        t = librosa.yin(y, fmin=70, fmax=340, sr=SR, frame_length=4096, hop_length=HOP)
        per.setdefault(sid, []).append(float(np.median(t)))
    print(f"=== {label} — pure synth clips ===")
    for s in sorted(per):
        v = np.array(per[s])
        print(f"  {s}: n={len(v):3d} med={np.median(v):6.1f}Hz std={v.std(ddof=0):5.1f} spread={np.percentile(v,95)-np.percentile(v,5):5.1f}Hz")
PY
