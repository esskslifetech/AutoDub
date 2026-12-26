#!/usr/bin/env bash
# One-command AutoDub v2 setup for WSL2 (Ubuntu) on an 8 GB laptop.
# Usage:  bash scripts/install_wsl.sh [--no-test]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_TESTS=1
[[ "${1:-}" == "--no-test" ]] && RUN_TESTS=0

echo "==> [1/5] System packages (requires sudo)"
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  build-essential cmake ninja-build pkg-config \
  libsndfile1-dev libfftw3-dev \
  espeak-ng ffmpeg python3 python3-venv python3-dev

echo "==> [2/5] Python virtual environment"
cd "$ROOT"
if [[ ! -d .venv ]]; then python3 -m venv .venv; fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip wheel

echo "==> [3/5] Python dependencies"
pip install -e .
pip install pytest pytest-asyncio pytest-timeout onnxruntime psutil blake3 soundfile

echo "==> [4/5] C++20 core (AVX2 DSP + TimelineFitter)"
bash scripts/build_cpp.sh

echo "==> [5/5] Environment file"
if [[ ! -f .env ]]; then
  cat > .env <<'EOF'
# Required: VoicePassport HMAC signing secret (use a long random value).
AUTODUB_PASSPORT_SECRET=change-me-to-a-long-random-secret
# Optional: C2PA signing certificate/key paths (unsigned sidecar is used otherwise).
# AUTODUB_C2PA_CERT=
# AUTODUB_C2PA_KEY_FILE=
EOF
  echo "    wrote .env (edit AUTODUB_PASSPORT_SECRET before real use)"
fi

if [[ "$RUN_TESTS" == "1" ]]; then
  echo "==> Running the test suite"
  pytest -q
fi

cat <<'EOF'

AutoDub v2 is ready.

  source .venv/bin/activate
  export $(grep -v '^#' .env | xargs)
  autodub run input.mp4 --to hi,es --quality fast -o demo_output/run

8 GB tip: copy scripts/wslconfig.example to %USERPROFILE%\.wslconfig on
Windows and restart WSL (wsl --shutdown) before big renders.
EOF
