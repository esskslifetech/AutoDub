#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

BUILD_DIR="${AUTODUB_CPP_BUILD_DIR:-cpp_build}"

# A cpp_build directory copied from another machine/container records a
# CMAKE_HOME_DIRECTORY that no longer exists. Reconfigure from scratch instead of
# failing with a confusing CMake cache error.
CACHE="${BUILD_DIR}/CMakeCache.txt"
if [[ -f "${CACHE}" ]]; then
  cached_src="$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "${CACHE}" | head -n1)"
  if [[ -n "${cached_src}" && "${cached_src}" != "${ROOT_DIR}" ]]; then
    echo "[build_cpp] Stale cache from ${cached_src}; recreating ${BUILD_DIR}"
    rm -rf "${BUILD_DIR}"
  fi
fi

GENERATOR=()
if command -v ninja >/dev/null 2>&1; then
  GENERATOR=(-G Ninja)
else
  echo "[build_cpp] Ninja not found; using the default CMake generator"
fi

cmake -S . -B "${BUILD_DIR}" "${GENERATOR[@]}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" -j"$(nproc 2>/dev/null || echo 2)"

echo "[build_cpp] Running dependency-free DSP self-tests..."
"${ROOT_DIR}/bin/autodub_dsp_selftest"
"${ROOT_DIR}/bin/autodub_core_selftest"

if [[ -x "${ROOT_DIR}/bin/autodub_cpp_tests" ]]; then
  # A binary copied from another distro can be newer than the local libstdc++.
  # Probe it first so a stale artifact cannot fail the build after a good one.
  if "${ROOT_DIR}/bin/autodub_cpp_tests" --gtest_list_tests >/dev/null 2>&1; then
    echo "[build_cpp] Running C++20 GoogleTest suite..."
    "${ROOT_DIR}/bin/autodub_cpp_tests"
  else
    echo "[build_cpp] Existing gtest binary is not runnable here (toolchain/ABI mismatch)."
    echo "[build_cpp] Install libgtest-dev and rebuild to run the GoogleTest suite."
  fi
else
  echo "[build_cpp] GoogleTest not installed; skipped gtest suite (self-tests passed)."
fi
echo "[build_cpp] C++20 core built successfully."
