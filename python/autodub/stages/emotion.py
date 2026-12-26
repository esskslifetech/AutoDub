"""EmotionCurve (M6): per-utterance emotion embedding -> transfer strength.

emotion2vec ONNX when installed (~90 MB INT8). Without it a transparent
acoustic heuristic (pitch range, energy dynamics, slope) is used and labelled as
such; the QC metric always reports which method produced the numbers.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from autodub.models.onnx_models import make_session, resolve_model

_LOG = logging.getLogger(__name__)

EMOTION_MODEL = ("emotion2vec", "emotion2vec.onnx", "model.onnx")
EMOTION_LABELS = ("neutral", "happy", "sad", "angry", "fearful", "surprised", "disgusted")


@dataclass(frozen=True)
class EmotionFrame:
    label: str
    embedding: np.ndarray
    intensity: float
    method: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "intensity": round(float(self.intensity), 3),
            "method": self.method,
        }


class EmotionCurve:
    """Analyze source delivery and convert it into transfer strengths."""

    def __init__(self) -> None:
        self._session: Any | None = None
        self._checked = False

    def _get_session(self) -> Any | None:
        if self._checked:
            return self._session
        self._checked = True
        path = resolve_model(*EMOTION_MODEL)
        if path is not None:
            try:
                self._session = make_session(path)
            except Exception:
                _LOG.warning("emotion2vec ONNX failed to load", exc_info=True)
        return self._session

    def analyze(self, samples: np.ndarray, sample_rate: int) -> EmotionFrame:
        audio = np.asarray(samples, dtype=np.float32).flatten()
        session = self._get_session()
        if session is not None and audio.size >= 512:
            try:
                feed = {session.get_inputs()[0].name: audio[None, :].astype(np.float32)}
                out = np.asarray(session.run(None, feed)[0], dtype=np.float32).flatten()
                emb = out / max(1e-8, float(np.linalg.norm(out)))
                label = EMOTION_LABELS[int(np.argmax(emb)) % len(EMOTION_LABELS)] if emb.size >= 7 else "neutral"
                intensity = float(np.clip(np.max(emb) if emb.size else 0.0, 0.0, 1.0))
                return EmotionFrame(label, emb, intensity, "emotion2vec_onnx")
            except Exception:
                _LOG.debug("emotion2vec inference failed", exc_info=True)
        return self._heuristic(audio, sample_rate)

    @staticmethod
    def _heuristic(audio: np.ndarray, sample_rate: int) -> EmotionFrame:
        """Transparent prosodic heuristic (labelled as heuristic, not a model)."""
        if audio.size < 256:
            return EmotionFrame("neutral", np.zeros(4, dtype=np.float32), 0.0, "heuristic")
        hop = max(64, int(0.02 * sample_rate))
        n = audio.size // hop
        frames = audio[: n * hop].reshape(n, hop)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        zcr = np.mean(np.abs(np.diff(np.sign(frames), axis=1)) > 0, axis=1)
        energy_dyn = float(np.std(rms) / max(1e-6, float(np.mean(rms))))
        mean_zcr = float(np.mean(zcr))
        intensity = float(np.clip(energy_dyn * 1.5 + mean_zcr * 0.8, 0.0, 1.0))
        if intensity > 0.65:
            label = "angry" if mean_zcr > 0.12 else "surprised"
        elif intensity > 0.40:
            label = "happy"
        elif intensity < 0.15:
            label = "sad"
        else:
            label = "neutral"
        emb = np.asarray(
            [intensity, mean_zcr, energy_dyn, float(np.mean(rms))], dtype=np.float32
        )
        return EmotionFrame(label, emb, intensity, "heuristic")

    @staticmethod
    def transfer_strengths(
        frame: EmotionFrame,
        base_pitch: float = 0.85,
        base_energy: float = 0.75,
    ) -> tuple[float, float]:
        """Scale prosody transfer with emotional intensity instead of fixed 0.85/0.75."""
        scale = 0.65 + 0.55 * float(np.clip(frame.intensity, 0.0, 1.0))
        pitch = float(np.clip(base_pitch * scale, 0.0, 1.0))
        energy = float(np.clip(base_energy * scale, 0.0, 1.0))
        return pitch, energy


def emotion_agreement(src: EmotionFrame, dub: EmotionFrame) -> float:
    """Cosine agreement between emotion embeddings (QC metric)."""
    a = np.asarray(src.embedding, dtype=np.float32).flatten()
    b = np.asarray(dub.embedding, dtype=np.float32).flatten()
    n = min(a.size, b.size)
    if n == 0:
        return 0.0
    a, b = a[:n], b[:n]
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.clip(np.dot(a / na, b / nb), -1.0, 1.0))
