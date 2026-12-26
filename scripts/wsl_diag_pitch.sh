#!/usr/bin/env bash
# Inspect per-utterance pitch targets/measurements to diagnose line-to-line pitch wobble.
set -uo pipefail
source /root/autodub-venv/bin/activate
NEW=/root/autodub/demo_output/ov_clone_run
OLD=/root/autodub/demo_output/youtube_pyttU8uIwE0_hinglish2

python - "$NEW" "$OLD" <<'PY'
import json, os, sys
new, old = sys.argv[1], sys.argv[2]

def load(p):
    if os.path.exists(p):
        try:
            return json.load(open(p))
        except Exception as e:
            return {"__err__": str(e)}
    return None

for tag, root in (("NEW(cloned)", new), ("OLD(fir)", old)):
    print("="*20, tag, root)
    for name in ("work/tts_ledger.json", "work/prosody_ledger.json"):
        p = os.path.join(root, name)
        d = load(p)
        print(f"-- {name}: {'MISSING' if d is None else 'present'}")
        if isinstance(d, dict):
            rows = d.get("rows") or d.get("utterances") or d.get("segments")
            print("   top keys:", list(d.keys())[:12])
            if isinstance(rows, list) and rows:
                print("   row keys:", list(rows[0].keys()))
                print("   sample row:", json.dumps(rows[0])[:400])
PY
echo "=== files in new work dir ==="
ls "$NEW/work" 2>/dev/null
