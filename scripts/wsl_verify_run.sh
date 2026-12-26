#!/usr/bin/env bash
# Verify AutoDub WSL run artifacts and (optionally) the API server.
set -uo pipefail
VENV="/root/autodub-venv"
RUN_DIR="/root/autodub/demo_output/wsl_run"

echo "=== run dir listing ==="
ls -la "$RUN_DIR" 2>/dev/null || { echo "MISSING: $RUN_DIR"; exit 1; }

echo
echo "=== dub media durations ==="
for f in "$RUN_DIR"/dub_*.mp4; do
  [ -e "$f" ] || continue
  dur=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$f")
  echo "$(basename "$f") -> ${dur}s"
done

echo
echo "=== qc_report.json (head) ==="
head -c 700 "$RUN_DIR/qc_report.json" 2>/dev/null || echo "(no qc_report.json)"
echo
echo "=== project.json keys (head) ==="
head -c 400 "$RUN_DIR/project.json" 2>/dev/null || echo "(no project.json)"
echo
echo "VERIFY_DONE"
