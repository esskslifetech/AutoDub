#!/usr/bin/env bash
# Diff the user's edited files (Windows working copy) vs the last-synced native build copy.
SRC="/mnt/c/Users/flopt/OneDrive/Desktop/Repos/esskslifetech/esskslifetech/AutoDub"
DST="/root/autodub"
for rel in python/autodub/stages/tts.py python/autodub/stages/prosody.py python/autodub/voices/character_trainer.py configs/default.yaml; do
  echo "################################################################"
  echo "### DIFF (build -> your-edit): $rel"
  echo "################################################################"
  diff -u --strip-trailing-cr "$DST/$rel" "$SRC/$rel" && echo "(no changes)"
  echo
done
echo "DIFF_DONE"
