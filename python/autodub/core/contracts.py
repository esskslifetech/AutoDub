"""Protobuf contract wrappers and serialization utilities for timeline.proto."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from google.protobuf import json_format

from autodub.v1 import timeline_pb2

# Re-export protobuf classes directly
DubProject = timeline_pb2.DubProject
MediaInfo = timeline_pb2.MediaInfo
Speaker = timeline_pb2.Speaker
VoicePassport = timeline_pb2.VoicePassport
Utterance = timeline_pb2.Utterance
Word = timeline_pb2.Word
Phoneme = timeline_pb2.Phoneme
Prosody = timeline_pb2.Prosody
SilenceContext = timeline_pb2.SilenceContext
Track = timeline_pb2.Track
DubSegment = timeline_pb2.DubSegment
FitStrategy = timeline_pb2.FitStrategy
MixPlan = timeline_pb2.MixPlan
QCReport = timeline_pb2.QCReport
StageTiming = timeline_pb2.StageTiming
PipelineRun = timeline_pb2.PipelineRun


def pack_embedding(vec: np.ndarray) -> bytes:
    """Pack a 256-d float32 speaker embedding into raw bytes."""
    arr = np.asarray(vec, dtype=np.float32).flatten()
    if arr.size != 256:
        padded = np.zeros(256, dtype=np.float32)
        n = min(256, arr.size)
        padded[:n] = arr[:n]
        arr = padded
    norm = float(np.linalg.norm(arr))
    if norm > 1e-8:
        arr = arr / norm
    return arr.tobytes()


def unpack_embedding(raw: bytes) -> np.ndarray:
    """Unpack raw bytes into a 256-d float32 numpy array."""
    if not raw:
        return np.zeros(256, dtype=np.float32)
    arr = np.frombuffer(raw, dtype=np.float32).copy()
    if arr.size != 256:
        out = np.zeros(256, dtype=np.float32)
        n = min(256, arr.size)
        out[:n] = arr[:n]
        return out
    return arr


def project_to_dict(project: DubProject) -> dict[str, Any]:
    """Convert DubProject protobuf message to a clean JSON-serializable dict."""
    return json_format.MessageToDict(
        project,
        preserving_proto_field_name=True,
        always_print_fields_with_no_presence=True,
    )


def dict_to_project(data: dict[str, Any]) -> DubProject:
    """Parse a dictionary back into a DubProject protobuf message."""
    proj = DubProject()
    json_format.ParseDict(data, proj, ignore_unknown_fields=True)
    return proj


def save_project_json(project: DubProject, path: str | Path) -> Path:
    """Save DubProject as formatted JSON (plus optional .pb sibling)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    d = project_to_dict(project)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2, ensure_ascii=False)
    pb_path = p.with_suffix(".pb")
    with open(pb_path, "wb") as f:
        f.write(project.SerializeToString())
    return p


def load_project_json(path: str | Path) -> DubProject:
    """Load DubProject from JSON or .pb file."""
    p = Path(path)
    if p.suffix == ".pb":
        proj = DubProject()
        proj.ParseFromString(p.read_bytes())
        return proj
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    return dict_to_project(data)


def fit_strategy_label(val: int) -> str:
    """Return human-readable label for FitStrategy enum integer."""
    mapping = {
        FitStrategy.FIT_NONE: "FIT_NONE",
        FitStrategy.FIT_TRANSLATE: "FIT_TRANSLATE",
        FitStrategy.FIT_DURATION: "FIT_DURATION",
        FitStrategy.FIT_STRETCH: "FIT_STRETCH",
        FitStrategy.FIT_GAP: "FIT_GAP",
        FitStrategy.FIT_OVERFLOW: "FIT_OVERFLOW",
    }
    return mapping.get(val, "FIT_NONE")
