#!/usr/bin/env bash
# Install AutoDub Python runtime into the WSL venv and verify imports.
# Heavy ML libs are CPU-only to keep the footprint small on this Windows host.
set -euo pipefail

VENV="/root/autodub-venv"
REPO="/root/autodub"
source "$VENV/bin/activate"
export PIP_DISABLE_PIP_VERSION_CHECK=1

echo "[deps] CPU torch (small wheel, no CUDA)..."
pip install --index-url https://download.pytorch.org/whl/cpu torch

echo "[deps] project (editable) + core stack..."
pip install -e "$REPO"

echo "[deps] audio / ASR / TTS / MT runtime..."
pip install librosa requests faster-whisper edge-tts

echo "[deps] import verification..."
python - <<'PY'
import autodub
from autodub import cpp
print("autodub version:", autodub.__version__)
print("cpp ext:", cpp.__file__ if hasattr(cpp, "__file__") else "ok")
import autodub.cli  # pulls uvicorn + full pipeline graph
import autodub.api.server  # fastapi app
from autodub.core.pipeline import PipelineExecutor  # all stages import cleanly
print("IMPORTS_OK")
PY

echo "[deps] DONE."
