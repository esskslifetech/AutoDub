#!/usr/bin/env bash
# Tail the OpenVoice clone run log and report stage/clone progress.
LOG="/root/ov_run.log"
echo "=== process ==="
pgrep -af "autodub.cli run" || echo "NO_PROC (run finished or died)"
echo "=== last 25 log lines ==="
tail -n 25 "$LOG" 2>/dev/null
echo "=== stage markers ==="
grep -aE "Stage [0-9]+|cloned=|prosody complete|Error|Traceback|Complete|RTF" "$LOG" 2>/dev/null | tail -n 20
echo "=== output dir ==="
ls -la /root/autodub/demo_output/ov_clone_run 2>/dev/null
