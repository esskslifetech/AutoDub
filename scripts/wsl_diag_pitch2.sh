#!/usr/bin/env bash
# Diagnose line-to-line pitch wobble: per-utterance F0 stats + intra-clip midpoint jump.
set -uo pipefail
source /root/autodub-venv/bin/activate
NEW=/root/autodub/demo_output/ov_clone_run
OLD=/root/autodub/demo_output/youtube_pyttU8uIwE0_hinglish2

python - "$NEW" "$OLD" <<'PY'
import json, os, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
import librosa

new, old = sys.argv[1], sys.argv[2]

def analyze(root, label):
    pj_p = os.path.join(root, "project.json")
    wav_p = os.path.join(root, "work", "mixed_hi_48k.wav")
    if not (os.path.exists(pj_p) and os.path.exists(wav_p)):
        print(f"[{label}] missing inputs: pj={os.path.exists(pj_p)} wav={os.path.exists(wav_p)}")
        return None
    proj = json.load(open(pj_p))
    sr = int(proj["media"].get("sample_rate") or 48000)
    y, _ = librosa.load(wav_p, sr=sr, mono=True)
    f0 = librosa.yin(y, fmin=70, fmax=340, sr=sr, frame_length=2048, hop_length=256)
    hop = 256
    spk = {u["utt_id"]: u.get("speaker_id", "?") for u in proj["utterances"]}
    per_spk = {}
    jumps = []
    for u in proj["utterances"]:
        uid = u["utt_id"]
        s0, s1 = int(u["start_sec"] * sr), int(u["end_sec"] * sr)
        if s1 - s0 < int(0.30 * sr):
            continue
        a, b = s0 // hop, min(f0.size, s1 // hop)
        if b - a < 8:
            continue
        seg = f0[a:b]
        med = float(np.median(seg))
        per_spk.setdefault(spk[uid], []).append(med)
        # intra-clip jump between first and second half (contour-lock splices at the midpoint)
        h = (b - a) // 2
        first, second = float(np.median(seg[:h])), float(np.median(seg[h:]))
        if first > 75 and second > 75:
            jumps.append((uid, spk[uid], 1200 * np.log2(second / first)))
    print("=" * 24, label)
    for s in sorted(per_spk):
        v = np.array(per_spk[s])
        print(f"  {s}: n={len(v):3d} med={np.median(v):6.1f}Hz  spread(p95-p5)={np.percentile(v,95)-np.percentile(v,5):6.1f}Hz  std={v.std(ddof=0):5.1f}")
    allmed = np.concatenate([np.array(v) for v in per_spk.values()])
    print(f"  ALL utt-median F0 std = {allmed.std(ddof=0):.1f} Hz  (line-to-line base-pitch instability)")
    j = np.array([x[2] for x in jumps])
    print(f"  midpoint half-to-half pitch jump: mean={np.mean(np.abs(j)):.1f} cent  p90={np.percentile(np.abs(j),90):.1f} cent  >60cent: {int((np.abs(j)>60).sum())}/{len(j)}")
    return per_spk

analyze(old, "BEFORE (FIR, per-utt pitch)")
analyze("/root/autodub/demo_output/youtube_pyttU8uIwE0_hinglish2", "MID (clone, per-utt pitch)")
analyze(new, "AFTER (clone + speaker register)")
PY
