#!/usr/bin/env bash
# Control measurement: is the "midpoint pitch jump" a splice artifact, or just natural
# sentence intonation? Measure the SAME metric on the original video's own voice track.
set -uo pipefail
source /root/autodub-venv/bin/activate

python - <<'PY'
import json, os, warnings
import numpy as np
warnings.filterwarnings("ignore")
import librosa

SR = 48000
HOP = 256
NEW = "/root/autodub/demo_output/ov_clone_run"
OLD = "/root/autodub/demo_output/youtube_pyttU8uIwE0_hinglish2"

def f0_track(y):
    return librosa.yin(y, fmin=70, fmax=340, sr=SR, frame_length=2048, hop_length=HOP)

def utt_windows(proj):
    return [(u["utt_id"], u.get("speaker_id", "?"), float(u["start_sec"]), float(u["end_sec"]))
            for u in proj["utterances"] if float(u["end_sec"]) - float(u["start_sec"]) >= 0.40]

def stats(track, wins, label):
    meds, jumps = {}, []
    for uid, sid, a, b in wins:
        i, j = int(a * SR) // HOP, min(track.size, int(b * SR) // HOP)
        if j - i < 10:
            continue
        seg = track[i:j]
        m = float(np.median(seg))
        meds.setdefault(sid, []).append(m)
        h = (j - i) // 2
        f1, f2 = float(np.median(seg[:h])), float(np.median(seg[h:]))
        if f1 > 75 and f2 > 75:
            jumps.append(1200 * np.log2(f2 / f1))
    j = np.abs(np.array(jumps))
    print(f"  {label}")
    for s in sorted(meds):
        v = np.array(meds[s])
        print(f"    {s}: n={len(v):3d} med={np.median(v):6.1f}Hz spread={np.percentile(v,95)-np.percentile(v,5):5.1f}Hz std={v.std(ddof=0):5.1f}")
    print(f"    |mid jump| mean={j.mean():6.1f}cent p90={np.percentile(j,90):6.1f}cent >60cent={int((j>60).sum())}/{len(j)}")

proj = json.load(open(f"{NEW}/project.json"))
wins = utt_windows(proj)

# Original video voice track (isolated utterances from the real actors) = natural control
src = librosa.load(f"{NEW}/work/source_norm_48k.wav", sr=SR, mono=True)[0]
print("== CONTROL: original actors' own voices ==")
stats(f0_track(src), wins, "SOURCE (real video)")

# Synthesized output tracks
for root, label in ((OLD, "Run A: FIR + per-utterance pitch targets"),
                    (NEW, "Run B: clone + per-speaker register")):
    p = os.path.join(root, "work", "mixed_hi_48k.wav")
    if os.path.exists(p):
        print(f"== {label} ==")
        stats(f0_track(librosa.load(p, sr=SR, mono=True)[0]), wins, label)

# Also measure the pre-mix synthesized clips directly (no BGM contamination)
print("== per-clip check on first 12 segments (synth only, no BGM) ==")
segdir = os.path.join(NEW, "work", "segments")
if os.path.isdir(segdir):
    fs = sorted(os.listdir(segdir))[:12]
    for f in fs:
        if not f.endswith(".wav"):
            continue
        y = librosa.load(os.path.join(segdir, f), sr=SR, mono=True)[0]
        if y.size < int(0.6 * SR):
            continue
        t = f0_track(y)
        h = t.size // 2
        f1, f2 = float(np.median(t[:h])), float(np.median(t[h:]))
        print(f"  {f[:28]:28s} med={np.median(t):6.1f}Hz  half-jump={1200*np.log2(max(f2,1)/max(f1,1)):+7.1f}cent")
