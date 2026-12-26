#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

echo "[setup_dev] Compiling Protobuf contracts..."
python3 -m grpc_tools.protoc -Iproto --python_out=python proto/autodub/v1/timeline.proto

echo "[setup_dev] Building C++20 Performance Core & GoogleTests..."
./scripts/build_cpp.sh

echo "[setup_dev] Installing Python package in editable mode..."
pip install --no-build-isolation --no-deps -e .

echo "[setup_dev] Building React + Vite Web Review Studio UI..."
(cd web && npm install && npm run build)

echo "[setup_dev] Ready! Run 'autodub --help' or 'pytest -v'."
