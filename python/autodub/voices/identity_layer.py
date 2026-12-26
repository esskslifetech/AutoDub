"""IdentityLayer: tone-colour conversion (ONNX) with an honest identity gate.

Design Law #1: identity is *measured*, never blended. Every conversion is scored
with ``cos(SE(dub), SE(ref))`` against the reference bank, accept >= 0.60,
good >= 0.70. A rejected candidate falls back (FIR timbre) and is flagged for
review; it is never reported as a success.

The ONNX converter contract (exported by ``scripts/export_models.py``):
  inputs:  "audio" float32 [1, N] waveform at 16 kHz
           "speaker" float32 [1, 256, 1] target speaker embedding
  outputs: "audio" float32 [1, M] converted waveform at 16 kHz
When the ONNX model is absent, the legacy OpenVoice converter is used only if
explicitly available; otherwise the carrier passes through unchanged.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from autodub.models.onnx_models import make_session, resolve_model
from autodub.utils.metrics import cosine_similarity
from autodub.voices.enroll import extract_speaker_embedding_256d

_LOG = logging.getLogger(__name__)

GATE_ACCEPT = 0.60
GATE_GOOD = 0.70
SCENE_LOCAL_WEIGHT = 0.30
TCC_ONNX = ("tcc_onnx", "tcc.onnx", "converter.onnx")
TCC_SAMPLE_RATE = 16000


@dataclass(frozen=True)
class RefClip:
    path: Path
    emotion: str = "neutral"
    intensity: float = 0.0


class EmotionMatchedRefs:
    """Index reference clips by emotion/register so a whispered line clones from
    whispered references instead of shouting ones."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = int(sample_rate)
        self._cache: dict[tuple[str, ...], list[RefClip]] = {}

    def index(self, paths: Sequence[Path | str]) -> list[RefClip]:
        key = tuple(str(Path(p)) for p in paths)
        if key in self._cache:
            return self._cache[key]
        from autodub.stages.emotion import EmotionCurve

        curve = EmotionCurve()
        clips: list[RefClip] = []
        for path in paths:
            p = Path(path)
            if not p.is_file():
                continue
            try:
                audio, sr = _read_wav(p)
                frame = curve.analyze(audio, sr)
                clips.append(RefClip(p, frame.label, float(frame.intensity)))
            except Exception:
                clips.append(RefClip(p, "neutral", 0.0))
        self._cache[key] = clips
        return clips

    @staticmethod
    def select(clips: Sequence[RefClip], line_emotion: str, max_clips: int = 6) -> list[Path]:
        if not clips:
            return []
        emotion = (line_emotion or "neutral").strip().lower()

        def rank(c: RefClip) -> tuple[int, float]:
            exact = 0 if c.emotion == emotion else (1 if c.emotion == "neutral" else 2)
            return exact, -c.intensity

        ordered = sorted(clips, key=rank)
        return [c.path for c in ordered[: max(1, int(max_clips))]]


@dataclass(frozen=True)
class IdentityGate:
    cosine: float
    accepted: bool
    good: bool
    reason: str = ""
    tau: float = 0.40

    def as_dict(self) -> dict[str, Any]:
        return {
            "identity_cosine": round(float(self.cosine), 4),
            "accepted": bool(self.accepted),
            "good": bool(self.good),
            "reason": self.reason,
            "tau": round(float(self.tau), 3),
        }


class IdentityLayer:
    """Per-speaker identity conversion with a measured acceptance gate."""

    def __init__(
        self,
        sample_rate: int = 48000,
        tau: float = 0.40,
        min_cosine: float = GATE_ACCEPT,
        best_of: int = 1,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.tau = float(tau)
        self.min_cosine = float(min_cosine)
        self.best_of = max(1, int(best_of))
        self._session: Any | None = None
        self._session_checked = False
        self._se_cache: dict[tuple[str, tuple[str, ...], str, float], np.ndarray] = {}
        self.emotion_refs = EmotionMatchedRefs(sample_rate)

    # -- models ---------------------------------------------------------
    def _get_session(self) -> Any | None:
        if self._session_checked:
            return self._session
        self._session_checked = True
        path = resolve_model(*TCC_ONNX)
        if path is not None:
            try:
                self._session = make_session(path)
            except Exception:
                _LOG.warning("TCC ONNX session failed to load", exc_info=True)
                self._session = None
        return self._session

    def converter_kind(self) -> str:
        if self._get_session() is not None:
            return "tcc-onnx"
        try:
            from autodub.voices import openvoice_clone

            if openvoice_clone.available():
                return "openvoice-legacy"
        except Exception:
            pass
        return "none"

    # -- identity measurement -------------------------------------------
    def reference_embedding(
        self,
        speaker_id: str,
        ref_clips: Sequence[Path | str],
        emotion: str | None = None,
        scene_local_weight: float = SCENE_LOCAL_WEIGHT,
    ) -> np.ndarray | None:
        """Embed the reference bank once per speaker; reject outlier clips.

        With ``emotion`` set the bank is adapted toward clips matching the source
        line's delivery: ``normalize(0.7 * global + 0.3 * local)`` by default.
        This selects *reference clips*, not output audio; the reported identity
        remains an honest cosine against this measured centroid.
        """
        usable = [Path(p) for p in ref_clips if Path(p).is_file()]
        if not usable:
            return None
        local_weight = float(np.clip(scene_local_weight, 0.0, 1.0))
        emotion_key = (emotion or "").strip().lower()
        all_paths = tuple(str(p) for p in usable)
        local_paths: tuple[str, ...] = ()
        if emotion_key and local_weight > 0.0:
            indexed = self.emotion_refs.index(usable)
            local_paths = tuple(
                str(p) for p in self.emotion_refs.select(indexed, emotion_key)
            )
        key = (
            str(speaker_id),
            all_paths,
            emotion_key,
            round(local_weight, 3),
        )
        if key in self._se_cache:
            return self._se_cache[key]

        def bank_centroid(paths: Sequence[str]) -> np.ndarray | None:
            embeddings: list[np.ndarray] = []
            for path in paths:
                try:
                    audio, sr = _read_wav(path)
                    emb, _ = extract_speaker_embedding_256d(audio, sr)
                    embeddings.append(np.asarray(emb, dtype=np.float32))
                except Exception:
                    _LOG.debug("reference embedding failed for %s", path, exc_info=True)
            if not embeddings:
                return None
            units = [e / max(1e-8, float(np.linalg.norm(e))) for e in embeddings]
            centroid = np.mean(units, axis=0)
            centroid /= max(1e-8, float(np.linalg.norm(centroid)))
            sims = [cosine_similarity(u, centroid) for u in units]
            threshold = max(0.0, float(np.median(sims)) - 0.18)
            kept = [u for u, s in zip(units, sims) if s >= threshold] or units
            avg = np.mean(kept, axis=0).astype(np.float32)
            avg /= max(1e-8, float(np.linalg.norm(avg)))
            return avg

        avg = bank_centroid(all_paths)
        if avg is None:
            return None
        if local_paths and local_paths != all_paths:
            local = bank_centroid(local_paths)
            if local is not None:
                mixed = (1.0 - local_weight) * avg + local_weight * local
                norm = float(np.linalg.norm(mixed))
                if norm > 1e-8:
                    avg = (mixed / norm).astype(np.float32)
        self._se_cache[key] = avg
        return avg

    def measure(
        self,
        dub_audio: np.ndarray,
        speaker_id: str,
        ref_clips: Sequence[Path | str],
        tau: float | None = None,
        emotion: str | None = None,
        scene_local_weight: float = SCENE_LOCAL_WEIGHT,
    ) -> IdentityGate:
        """Honest cos(SE(dub), SE(ref)); no blending, no MOS mapping."""
        ref_se = self.reference_embedding(speaker_id, ref_clips, emotion, scene_local_weight)
        if ref_se is None:
            return IdentityGate(0.0, False, False, "no_reference", self.tau if tau is None else tau)
        if dub_audio is None or dub_audio.size < 256:
            return IdentityGate(0.0, False, False, "empty_dub", self.tau if tau is None else tau)
        dub_se, _ = extract_speaker_embedding_256d(np.asarray(dub_audio, dtype=np.float32), self.sample_rate)
        cos = cosine_similarity(dub_se, ref_se)
        return IdentityGate(
            cosine=cos,
            accepted=cos >= self.min_cosine,
            good=cos >= GATE_GOOD,
            reason="" if cos >= self.min_cosine else "below_min_cosine",
            tau=self.tau if tau is None else tau,
        )

    # -- conversion -----------------------------------------------------
    def _convert_once(
        self,
        audio: np.ndarray,
        tgt_se: np.ndarray,
        tau: float,
        speaker_id: str,
        ref_clips: Sequence[Path | str],
    ) -> np.ndarray | None:
        session = self._get_session()
        if session is not None:
            try:
                wav = _resample(audio, self.sample_rate, TCC_SAMPLE_RATE)
                inputs = {i.name for i in session.get_inputs()}
                feed: dict[str, Any] = {}
                if "audio" in inputs:
                    feed["audio"] = wav[None, :].astype(np.float32)
                else:
                    feed[session.get_inputs()[0].name] = wav[None, :].astype(np.float32)
                spk_name = "speaker" if "speaker" in inputs else session.get_inputs()[1].name
                feed[spk_name] = tgt_se.reshape(1, -1, 1).astype(np.float32)
                out = session.run(None, feed)[0]
                converted = np.asarray(out, dtype=np.float32).reshape(-1)
                return _resample(converted, TCC_SAMPLE_RATE, self.sample_rate)
            except Exception:
                _LOG.warning("TCC ONNX conversion failed", exc_info=True)
                return None

        try:
            from autodub.voices import openvoice_clone

            if not openvoice_clone.available():
                return None
            # Legacy backend is explicit and still gated honestly below.
            return openvoice_clone.convert_to_speaker(
                audio,
                self.sample_rate,
                speaker_id,
                [Path(p) for p in ref_clips],
                tau=tau,
                best_of=1,
                verify=False,
            )
        except Exception:
            _LOG.debug("legacy converter unavailable", exc_info=True)
            return None

    def convert(
        self,
        carrier_audio: np.ndarray,
        speaker_id: str,
        ref_clips: Sequence[Path | str],
        emotion: str | None = None,
        scene_local_weight: float = SCENE_LOCAL_WEIGHT,
    ) -> tuple[np.ndarray | None, IdentityGate]:
        """Convert timbre toward the reference speaker; return (audio|None, measured gate)."""
        audio = np.asarray(carrier_audio, dtype=np.float32).flatten()
        tgt_se = self.reference_embedding(speaker_id, ref_clips, emotion, scene_local_weight)
        if tgt_se is None:
            return None, IdentityGate(0.0, False, False, "no_reference", self.tau)
        if audio.size < 256:
            return None, IdentityGate(0.0, False, False, "empty_carrier", self.tau)

        taus = [self.tau]
        if self.best_of > 1:
            taus = [float(np.clip(self.tau + d, 0.02, 0.92)) for d in (-0.10, 0.0, 0.10)][: self.best_of]

        best_audio: np.ndarray | None = None
        best_gate = IdentityGate(0.0, False, False, "no_candidate", self.tau)
        for tau in taus:
            out = self._convert_once(audio, tgt_se, tau, speaker_id, ref_clips)
            if out is None or out.size == 0:
                continue
            gate = self.measure(
                out,
                speaker_id,
                ref_clips,
                tau=tau,
                emotion=emotion,
                scene_local_weight=scene_local_weight,
            )
            if gate.cosine > best_gate.cosine:
                best_audio, best_gate = out, gate
            if gate.accepted:
                break
        if best_audio is None:
            return None, best_gate
        if not best_gate.accepted:
            return None, IdentityGate(
                best_gate.cosine, False, best_gate.good, "rejected_after_retry", best_gate.tau
            )
        return best_audio, best_gate


def _read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    return np.asarray(audio, dtype=np.float32), int(sr)


def _resample(audio: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst or audio.size == 0:
        return np.asarray(audio, dtype=np.float32)
    try:
        from scipy.signal import resample_poly

        g = np.gcd(int(src), int(dst))
        return np.asarray(resample_poly(audio, dst // g, src // g), dtype=np.float32)
    except Exception:
        n_out = int(round(audio.size * dst / float(src)))
        return np.interp(np.linspace(0, audio.size - 1, n_out), np.arange(audio.size), audio).astype(np.float32)
