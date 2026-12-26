#!/usr/bin/env bash
# Sync the user's edited Python+configs into the native build copy, then byte-compile & import.
set -uo pipefail
SRC="/mnt/c/Users/flopt/OneDrive/Desktop/Repos/esskslifetech/esskslifetech/AutoDub"
DST="/root/autodub"
VENV="/root/autodub-venv"
source "$VENV/bin/activate"

echo "=== rsync python/autodub + configs (no --delete, keeps built .so) ==="
rsync -a --exclude '__pycache__' "$SRC/python/autodub/" "$DST/python/autodub/"
rsync -a "$SRC/configs/" "$DST/configs/"

echo "=== py_compile edited files ==="
python -m py_compile \
  "$DST/python/autodub/stages/tts.py" \
  "$DST/python/autodub/stages/prosody.py" \
  "$DST/python/autodub/voices/openvoice_clone.py" \
  "$DST/python/autodub/voices/character_trainer.py" && echo "COMPILE_OK" || echo "COMPILE_FAIL"

echo "=== import check ==="
python -c "import autodub.stages.prosody as p; from autodub.voices import openvoice_clone as o; print('PROSODY_OK clone_available=', o.available())" && echo "IMPORT_OK" || echo "IMPORT_FAIL"
python - <<'PY'
import traceback
try:
    import autodub.stages.tts as tts
    import autodub.stages.prosody as prosody
    import autodub.core.pipeline as pl
    from autodub.stages.tts import run_tts, synthesize_segment_with_l2
    from autodub.stages.prosody import run_prosody, transfer_utterance_prosody
    print("tts.STAGE_ALGO_VERSION =", getattr(tts, "STAGE_ALGO_VERSION", "(none)"))
    print("IMPORT_OK")
except Exception:
    traceback.print_exc()
    print("IMPORT_FAIL")
PY
echo "CHECK_DONE"
