#!/usr/bin/env bash
# Run the full Hinglish dub with OpenVoice timbre cloning enabled, in the background.
set -uo pipefail
SRC="/mnt/c/Users/flopt/OneDrive/Desktop/Repos/esskslifetech/esskslifetech/AutoDub"
DST="/root/autodub"
VENV="/root/autodub-venv"
LOG="/root/ov_run.log"
VIDEO="$DST/demo_output/youtube_pyttU8uIwE0/source_video.mp4"
OUT="$DST/demo_output/ov_clone_run"

# Fresh sync of python + configs so the edited prosody/openvoice code is used.
source "$VENV/bin/activate"
rsync -a --exclude '__pycache__' "$SRC/python/autodub/" "$DST/python/autodub/"
rsync -a "$SRC/configs/" "$DST/configs/"

if [ ! -f "$VIDEO" ]; then
  echo "MISSING_VIDEO $VIDEO"; exit 2
fi
mkdir -p "$OUT"
cd "$DST" || exit 3
: > "$LOG"
nohup python -m autodub.cli run "$VIDEO" --to hi --quality fast --output "$OUT" >>"$LOG" 2>&1 &
echo "PID=$!"
echo "LOG=$LOG"
echo "STARTED"
