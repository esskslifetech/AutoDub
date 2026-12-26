"""ONNX model resolution and CPU session factory.

All inference in the default path goes through ONNX Runtime on the CPU with a
fixed thread policy sized for the 2-core / 4-thread reference machine:
``intra_op=2`` (physical cores), ``inter_op=1``. Never oversubscribe 4 threads.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from autodub.core.config import REPO_ROOT

DEFAULT_MODELS_DIR = REPO_ROOT / "models"
INTRA_OP_THREADS = 2
INTER_OP_THREADS = 1


def models_dir() -> Path:
    """Models root, overridable with ``AUTODUB_MODELS_DIR``."""
    env = os.environ.get("AUTODUB_MODELS_DIR", "").strip()
    return Path(env) if env else DEFAULT_MODELS_DIR


def resolve_model(subdir: str, *filenames: str) -> Path | None:
    """Return the first existing model file under ``models/<subdir>`` (or None).

    A recursive filename search tolerates HuggingFace-style nested layouts.
    """
    base = models_dir() / subdir
    if not base.exists():
        return None
    for name in filenames:
        direct = base / name
        if direct.is_file():
            return direct
    for name in filenames:
        for nested in base.rglob(name):
            if nested.is_file():
                return nested
    return None


def make_session(
    model_path: str | Path,
    *,
    intra_op: int = INTRA_OP_THREADS,
    inter_op: int = INTER_OP_THREADS,
) -> Any:
    """Create a CPU-only ONNX Runtime session with the project thread policy."""
    import onnxruntime as ort  # type: ignore[import-not-found]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(intra_op))
    opts.inter_op_num_threads = max(1, int(inter_op))
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
