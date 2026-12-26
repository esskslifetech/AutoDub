#!/usr/bin/env bash
# Clean up the polluted Windows output folder (caused by a mangled rsync) and
# copy the REAL dub deliverables from the native build output using plain cp.
set -uo pipefail

pkill -9 -f 'rsync' 2>/dev/null || true

POLLUTED="/mnt/c/Users/flopt/OneDrive/Desktop/Repos/esskslifetech/esskslifetech/AutoDub/demo_output/youtube_pyttU8uIwE0_hinglish2"
SRC="/root/autodub/demo_output/youtube_pyttU8uIwE0_hinglish2"

echo "=== polluted folder top-level (before) ==="
ls -la "$POLLUTED" 2>/dev/null | head -40

echo
echo "=== removing polluted folder ==="
rm -rf --one-file-system "$POLLUTED" 2>/dev/null || rm -rf "$POLLUTED"
echo "removed=$?"

echo
echo "=== real dub output present natively? ==="
ls -la "$SRC" | grep -vE '^total'

echo
echo "=== copying deliverables to clean Windows folder ==="
mkdir -p "$POLLUTED"
for f in dub_hi.mp4 qc_report.json project.json project.pb c2pa_manifest.json subtitles_hi.srt subtitles_hi.vtt; do
  if [ -f "$SRC/$f" ]; then cp -f "$SRC/$f" "$POLLUTED/$f"; echo "copied $f"; fi
done
if [ -d "$SRC/voices" ]; then mkdir -p "$POLLUTED/voices"; cp -f "$SRC"/voices/* "$POLLUTED/voices/" 2>/dev/null; echo "copied voices/"; fi

echo
echo "=== final Windows folder ==="
ls -la "$POLLUTED" | grep -vE '^total'
echo "FIXUP_DONE"
