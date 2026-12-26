"""ONNX and CTranslate2 model quantization & export manifest utilities."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from autodub.models.registry import MODEL_REGISTRY

# Expected ONNX I/O contracts for the v2 stack. These document what the runtime
# loaders feed and read; missing weights fail honestly (fallback), never silently.
EXPORT_CONTRACTS: dict[str, dict[str, Any]] = {
    "tcc-onnx": {
        "inputs": {"audio": "[1, N] float32 @16 kHz", "speaker": "[1, 256, 1] float32"},
        "outputs": {"audio": "[1, M] float32 @16 kHz"},
        "notes": "OpenVoice V2 tone-colour converter, MIT. Residual is resampled back to the bus rate.",
    },
    "audioseal": {
        "inputs": {"audio": "[1, 1, N] float32 @16 kHz"},
        "outputs": {"audio": "[1, 1, N] float32 @16 kHz", "message": "detector: score + bits"},
        "notes": "Embed at 16 kHz; add only the residual at 48 kHz to keep the bus pristine.",
    },
    "dnsmos": {
        "inputs": {"features": "official P.835 feature tensor"},
        "outputs": {"sig_bak_ovr": "[3] float32"},
        "notes": "Waveform path is only accepted if the installed model declares it.",
    },
    "emotion2vec": {
        "inputs": {"input": "[1, N] float32 @16 kHz"},
        "outputs": {"embedding": "[1, D] float32"},
    },
    "semantic-embedder": {
        "inputs": {"input_ids": "[2, T] int64", "attention_mask": "[2, T] int64"},
        "outputs": {"last_hidden_state": "[2, T, D] or pooled [2, D]"},
        "notes": "Multilingual MiniLM-class sentence embedder for MeaningGuard.",
    },
    "silero-vad-v5": {
        "inputs": {"input": "[1, 512] float32 @16 kHz", "state": "[2, 1, 128]", "sr": "int64"},
        "outputs": {"output": "[1, 1] probability", "stateN": "[2, 1, 128]"},
    },
}


def export_model_manifest(
    output_dir: str | Path,
    models: list[str] | None = None,
    precision: str = "int8",
) -> dict[str, Any]:
    """Export quantization and ONNX/CTranslate2 deployment descriptors for specified models."""
    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    selected = models or list(MODEL_REGISTRY.keys())

    exported: list[dict[str, Any]] = []
    for mid in selected:
        if mid not in MODEL_REGISTRY:
            continue
        card = MODEL_REGISTRY[mid]
        digest = hashlib.sha256(f"{card.model_id}:{precision}:{card.architecture}".encode()).hexdigest()[:16]
        artifact_path = out_p / f"{card.model_id}.{precision}.onnx.json"
        descriptor = {
            "model_id": card.model_id,
            "stage": card.stage,
            "architecture": card.architecture,
            "target_precision": precision.upper(),
            "opset_version": 18,
            "dynamic_axes": {"audio_frames": [0, 1], "batch_size": [0]},
            "sha256_prefix": digest,
            "exported_unix": int(time.time()),
        }
        if card.model_id in EXPORT_CONTRACTS:
            descriptor["io_contract"] = EXPORT_CONTRACTS[card.model_id]
        with open(artifact_path, "w", encoding="utf-8") as f:
            json.dump(descriptor, f, indent=2)
        exported.append(descriptor)

    summary_path = out_p / "export_manifest.json"
    summary = {"precision": precision.upper(), "count": len(exported), "models": exported}
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
