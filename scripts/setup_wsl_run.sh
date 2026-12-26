#!/usr/bin/env bash
# Provisions AutoDub inside WSL2 Ubuntu: native copy -> apt toolchain -> C++ ext -> venv.
# Idempotent-ish; run from anywhere. Target layout lives in native ext4 (fast, no drvfs pitfalls).
set -euo pipefail

SRC="/mnt/c/Users/flopt/OneDrive/Desktop/Repos/esskslifetech/esskslifetech/AutoDub"
DST="/root/autodub"
VENV="/root/autodub-venv"
export DEBIAN_FRONTEND=noninteractive

echo "[setup] apt toolchain..."
# Tolerate a partial `update` (e.g. a stray PPA/foreign-suite repo) so core packages still install.
apt-get update -y || true
apt-get install -y --no-install-recommends \
  build-essential cmake ninja-build pkg-config git rsync curl \
  libsndfile1-dev libfftw3-dev libeigen3-dev \
  python3-dev python3-venv python3-pip \
  ffmpeg espeak-ng protobuf-compiler

echo "[setup] syncing repo to native fs: $DST"
mkdir -p "$DST"
rsync -a --delete \
  --exclude cpp_build --exclude node_modules --exclude web/node_modules \
  --exclude .git --exclude '**/__pycache__' --exclude '*.egg-info' \
  "$SRC"/ "$DST"/

echo "[setup] venv: $VENV"
python3 -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip setuptools wheel
pip install pybind11

echo "[setup] building C++ extension..."
cd "$DST"
cmake -S . -B cpp_build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build cpp_build -j"$(nproc)"
echo "[setup] _autodub_cpp built:"
ls -1 python/autodub/_autodub_cpp*.so

echo "[setup] DONE. Next: pip install project deps + run."
