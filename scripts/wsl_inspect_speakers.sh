#!/usr/bin/env bash
# Inspect speaker detection & assignment in a dub project.json.
set -uo pipefail
PJ="${1:-/root/autodub/demo_output/youtube_pyttU8uIwE0_hinglish2/project.json}"
python - "$PJ" <<'PY'
import json, sys, collections
pj = sys.argv[1]
d = json.load(open(pj, encoding="utf-8"))
spk = d.get("speakers", [])
print("FILE:", pj)
print("num_speakers =", len(spk))
for s in spk:
    print("  speaker:", s.get("speaker_id"), "| name:", s.get("display_name"),
          "| avg_pitch_hz:", s.get("avg_pitch_hz"))
utts = d.get("utterances", [])
cnt = collections.Counter(u.get("speaker_id") for u in utts)
print("num_utterances =", len(utts))
print("utterances per speaker:", dict(cnt))
# print a few sample utterance speaker assignments with source text
for u in utts[:12]:
    print("   ", u.get("utt_id"), u.get("speaker_id"), "|",
          (u.get("text_src") or "")[:50])
PY
