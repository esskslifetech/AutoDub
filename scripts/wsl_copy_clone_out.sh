#!/usr/bin/env bash
# Copy the OpenVoice-cloned Hinglish dub deliverables to a Windows-visible folder.
set -uo pipefail
SRC=/root/autodub/demo_output/ov_clone_run
DST="/mnt/c/Users/flopt/OneDrive/Desktop/Repos/esskslifetech/esskslifetech/AutoDub/demo_output/ov_clone_run"
mkdir -p "$DST"
for f in dub_hi.mp4 qc_report.json project.json subtitles_hi.srt subtitles_hi.vtt c2pa_manifest.json; do
  [ -f "$SRC/$f" ] && cp -f "$SRC/$f" "$DST/$f" && echo "copied $f"
done
echo "=== windows-side listing ==="
ls -la "$DST"
