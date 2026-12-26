"""OpenVoice V2 zero-shot timbre cloning helper.

Wraps the vendored ``openvoice.api.ToneColorConverter`` so the dubbing pipeline can
transfer the *actual timbre* of each on-screen speaker (from their isolated video
audio) onto a synthesized carrier clip. Pitch/contour and prosody are preserved by
OpenVoice (it only changes tone color), so this complements — not replaces — the
existing pitch/prosody lock.

Reference handling
------------------
The converter is only as good as its target embedding.  A single long pooled wav
lets one noisy scene dominate; therefore this module accepts a *sequence* of
clean reference clips, embeds each one independently, rejects outliers and
averages the rest.  When Stage 7 wrote ``discriminative_speaker_ses.pt`` (the
same speaker embedding with the shared room/microphone component removed) it is
blended in to sharpen identity.

Candidate verification
----------------------
OpenVoice's ``tau`` is posterior-encoder noise, not an identity strength, so a
single roll of the dice can land on a poor timbre.  ``convert_to_speaker`` can
render a small tau grid (best-of-N) and keep the candidate whose own embedding is
closest to the target speaker embedding.  ``verify`` rejects candidates below a
minimum cosine similarity so the caller can fall back to the FIR timbre path.

All heavy state is lazily built and cached process-wide.  The converter runs on
CPU (no CUDA assumed) and the output watermark is intentionally disabled
(synthetic disclosure is handled elsewhere via the C2PA manifest).
"""

from __future__ import annotations

import hashlib
import logging
import os
import sys
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "DEFAULT_DISCRIMINATIVE_WEIGHT",
    "available",
    "convert_to_speaker",
    "ensure_openvoice_importable",
    "get_target_se",
    "last_conversion",
    "reset_cache",
]

_LOG = logging.getLogger(__name__)

_LOCK = threading.Lock()
_converter: Any | None = None
# (speaker_id, reference fingerprint, discriminative weight, disc fingerprint)
_TARGET_SE: dict[tuple[str, str, float, str, float, str], Any] = {}
_TARGET_INFO: dict[tuple[str, str, float, str, float, str], dict[str, Any]] = {}
_DISC_CACHE: dict[str, tuple[str, Any]] = {}
_EMOTION_REFS: Any | None = None
_OPENVOICE_PATH_READY = False
_THREAD_STATS = threading.local()

DEFAULT_DISCRIMINATIVE_WEIGHT = 0.25
DEFAULT_SCENE_LOCAL_WEIGHT = 0.30
DEFAULT_TAU = 0.40
MIN_EMBED_SAMPLES_SEC = 0.10
MAX_BEST_OF = 6

RefInput = Path | str | Sequence[Path | str]


def _weights_dir() -> Path:
    from autodub.core.config import REPO_ROOT

    return Path(REPO_ROOT) / "models" / "openvoice_v2" / "converter"


def available() -> bool:
    """True when the converter checkpoint + config are present on disk."""
    d = _weights_dir()
    return (d / "checkpoint.pth").exists() and (d / "config.json").exists()


def ensure_openvoice_importable() -> None:
    """The vendored code does ``from openvoice import ...``; expose python/autodub on sys.path."""
    global _OPENVOICE_PATH_READY
    if _OPENVOICE_PATH_READY:
        return
    pkg_root = Path(__file__).resolve().parents[1]  # .../python/autodub
    if str(pkg_root) not in sys.path:
        sys.path.insert(0, str(pkg_root))
    _OPENVOICE_PATH_READY = True


def _install_text_stub() -> None:
    """Expose a placeholder ``openvoice.text`` when the optional G2P stack is absent.

    The vendored ``openvoice.api`` imports ``openvoice.text`` at module scope even
    though ``ToneColorConverter`` never touches it.  That package pulls in
    pypinyin/jieba/inflect/unidecode, which are not required for cloning.  A stub
    keeps the import graph light and fails loudly only if text synthesis is
    actually attempted.
    """
    import types

    if "openvoice.text" in sys.modules:
        return
    stub = types.ModuleType("openvoice.text")

    def text_to_sequence(*_args: Any, **_kwargs: Any) -> list[int]:
        raise RuntimeError(
            "OpenVoice text frontend dependencies are not installed; "
            "only tone-color conversion is available"
        )

    stub.text_to_sequence = text_to_sequence  # type: ignore[attr-defined]
    sys.modules["openvoice.text"] = stub


def _import_tone_color_converter() -> Any:
    ensure_openvoice_importable()
    try:
        from openvoice.api import ToneColorConverter
    except ImportError:
        # A failed import removes the partially built module; retry once with a
        # text stub.  Missing hard dependencies (torch, librosa, ...) still raise.
        _LOG.debug("openvoice.api import failed; retrying without text frontend", exc_info=True)
        sys.modules.pop("openvoice.api", None)
        _install_text_stub()
        from openvoice.api import ToneColorConverter

    return ToneColorConverter


def get_converter():
    global _converter
    with _LOCK:
        if _converter is None:
            ToneColorConverter = _import_tone_color_converter()

            d = _weights_dir()
            conv = ToneColorConverter(str(d / "config.json"), device="cpu", enable_watermark=False)
            conv.load_ckpt(str(d / "checkpoint.pth"))
            conv.model.eval()
            _converter = conv
    return _converter


def _sample_rate() -> int:
    tc = get_converter()
    return int(tc.hps.data.sampling_rate)


def _write_tmp(y: np.ndarray, sr: int) -> str:
    import soundfile as sf

    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    arr = np.ascontiguousarray(np.asarray(y, dtype=np.float32))
    sf.write(path, arr, sr)
    return path


# ---------------------------------------------------------------------------
# Reference resolution / fingerprinting
# ---------------------------------------------------------------------------


def _as_paths(ref_wav: RefInput | None) -> list[Path]:
    """Normalise a single path / sequence of paths into existing non-empty wav files."""
    if ref_wav is None:
        return []
    if isinstance(ref_wav, (str, os.PathLike)):
        items: list[Any] = [ref_wav]
    else:
        try:
            items = list(ref_wav)
        except TypeError:
            return []

    paths: list[Path] = []
    seen: set[str] = set()
    for item in items:
        try:
            path = Path(item)
        except TypeError:
            continue
        try:
            key = str(path.resolve())
            if key in seen or not path.is_file() or path.stat().st_size <= 0:
                continue
        except OSError:
            continue
        seen.add(key)
        paths.append(path)
    return paths


def _file_fingerprint(paths: Sequence[Path], extra: Sequence[str] = ()) -> str:
    h = hashlib.sha256()
    for path in paths:
        try:
            st = path.stat()
        except OSError:
            continue
        h.update(str(path.resolve()).encode("utf-8"))
        h.update(str(st.st_size).encode("utf-8"))
        h.update(str(int(st.st_mtime_ns)).encode("utf-8"))
    for item in extra:
        h.update(str(item).encode("utf-8"))
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Embedding extraction / aggregation
# ---------------------------------------------------------------------------


def _embedding_from_samples(tc: Any, samples: np.ndarray, sr: int) -> Any | None:
    """Embed a mono clip with OpenVoice's reference encoder (shape ``[1, 256, 1]``)."""
    import torch

    y = np.asarray(samples, dtype=np.float32).flatten()
    ov_sr = int(tc.hps.data.sampling_rate)
    if float(y.size) / float(max(1, int(sr))) < MIN_EMBED_SAMPLES_SEC:
        return None
    if int(sr) != ov_sr:
        import librosa

        y = librosa.resample(y, orig_sr=int(sr), target_sr=ov_sr).astype(np.float32)
    if y.size < int(tc.hps.data.filter_length):
        return None
    y = np.ascontiguousarray(y, dtype=np.float32)

    ensure_openvoice_importable()
    from openvoice.mel_processing import spectrogram_torch

    tensor = torch.from_numpy(y).unsqueeze(0).to(tc.device)
    spec = spectrogram_torch(
        tensor,
        tc.hps.data.filter_length,
        tc.hps.data.sampling_rate,
        tc.hps.data.hop_length,
        tc.hps.data.win_length,
        center=False,
    )
    with torch.no_grad():
        emb = tc.model.ref_enc(spec.transpose(1, 2)).unsqueeze(-1)
    return emb.detach()


def _embedding_from_path(tc: Any, path: Path) -> Any | None:
    try:
        import librosa

        audio, sr = librosa.load(str(path), sr=int(tc.hps.data.sampling_rate))
        return _embedding_from_samples(tc, np.asarray(audio, dtype=np.float32), int(sr))
    except Exception:
        _LOG.debug("reference embedding failed: %s", path, exc_info=True)
        return None


def _unit_rows(embeddings: Sequence[Any]) -> Any:
    import torch

    flat = torch.stack([e.reshape(-1).float() for e in embeddings], dim=0)
    norms = torch.norm(flat, dim=1, keepdim=True).clamp_min(1e-8)
    return flat / norms, norms.squeeze(1)


def _robust_average(embeddings: Sequence[Any]) -> tuple[Any, dict[str, Any]]:
    """Average embeddings after rejecting clips that disagree with the majority."""
    import torch

    if not embeddings:
        return None, {}
    if len(embeddings) == 1:
        return embeddings[0], {"clips": 1, "used": 1, "consistency": 1.0}

    units, norms = _unit_rows(embeddings)
    centroid = torch.mean(units, dim=0)
    centroid = centroid / torch.norm(centroid).clamp_min(1e-8)
    sims = torch.matmul(units, centroid)
    sims_np = sims.detach().cpu().numpy().astype(np.float32)

    median = float(np.median(sims_np))
    threshold = max(0.0, median - 0.18)
    keep = np.where(sims_np >= threshold)[0]
    if keep.size < min(2, len(embeddings)):
        keep = np.asarray([int(np.argmax(sims_np))], dtype=np.int64)

    weights = np.clip(sims_np[keep], 0.0, None) ** 2
    if float(weights.sum()) <= 1e-8:
        weights = np.ones_like(weights)
    w = torch.from_numpy(weights.astype(np.float32)).to(units.device)
    avg_unit = torch.sum(units[keep] * w[:, None], dim=0)
    avg_unit = avg_unit / torch.norm(avg_unit).clamp_min(1e-8)
    # Preserve the magnitude the OpenVoice speaker layer expects.
    magnitude = torch.mean(norms[keep])
    avg = (avg_unit * magnitude).reshape(embeddings[0].shape)
    info = {
        "clips": int(len(embeddings)),
        "used": int(keep.size),
        "consistency": round(float(np.mean(sims_np[keep])), 4),
    }
    return avg, info


def _load_discriminative(voices_dir: Path | None, speaker_id: str) -> tuple[Any | None, str]:
    if voices_dir is None:
        return None, ""
    path = Path(voices_dir) / "discriminative_speaker_ses.pt"
    try:
        if not path.is_file():
            return None, ""
        fingerprint = _file_fingerprint([path])
        cache_key = str(path.resolve())
        with _LOCK:
            cached = _DISC_CACHE.get(cache_key)
        if cached is not None and cached[0] == fingerprint:
            payload = cached[1]
        else:
            import torch

            loaded = torch.load(str(path), map_location="cpu")
            payload = loaded if isinstance(loaded, dict) else None
            with _LOCK:
                _DISC_CACHE[cache_key] = (fingerprint, payload)
        if payload is None:
            return None, fingerprint
        emb = payload.get(speaker_id)
        if emb is None:
            return None, fingerprint
        emb = emb.detach().float() if hasattr(emb, "detach") else torch.as_tensor(emb).float()
        return emb, fingerprint
    except Exception:
        _LOG.debug("discriminative speaker embedding load failed", exc_info=True)
        return None, ""


def _blend_discriminative(raw: Any, disc: Any, weight: float) -> Any:
    import torch

    w = float(np.clip(weight, 0.0, 1.0))
    if w <= 0.0 or disc is None:
        return raw
    a = raw.reshape(-1).float()
    b = disc.reshape(-1).float()
    if a.numel() != b.numel():
        return raw
    a = a / torch.norm(a).clamp_min(1e-8)
    b = b / torch.norm(b).clamp_min(1e-8)
    blended = (1.0 - w) * a + w * b
    blended = blended / torch.norm(blended).clamp_min(1e-8)
    return (blended * torch.norm(raw.reshape(-1))).reshape(raw.shape)


# ---------------------------------------------------------------------------
# Public embedding API
# ---------------------------------------------------------------------------


def get_target_se(
    speaker_id: str,
    ref_wav: RefInput,
    *,
    voices_dir: Path | None = None,
    discriminative_weight: float = 0.0,
    emotion: str | None = None,
    scene_local_weight: float = 0.0,
) -> Any | None:
    """Embedding of the actual speaker, robustly averaged over their reference clips.

    ``ref_wav`` accepts a single path (backwards compatible) or a sequence of
    clean clips from :mod:`autodub.voices.reference`.  Results are cached by the
    exact reference files, the discriminative weight and its sidecar file, so
    re-running Stage 7 invalidates the cache automatically.

    With ``emotion`` and ``scene_local_weight > 0`` the bank is adapted toward
    clips from the same delivery (the default 70/30 global/local split), so a
    whispered scene borrows more from whispered references.  The resulting
    centroid is still the *reference*; identity QC is always measured against it
    with a cosine, never reported as a blended score.
    """
    paths = _as_paths(ref_wav)
    if not paths:
        return None

    weight = float(np.clip(discriminative_weight, 0.0, 1.0))
    local_weight = float(np.clip(scene_local_weight, 0.0, 1.0))
    emotion_key = (emotion or "").strip().lower()
    ref_fp = _file_fingerprint(paths)
    disc_dir = Path(voices_dir) if voices_dir is not None else paths[0].parent
    disc, disc_fp = _load_discriminative(disc_dir, speaker_id) if weight > 0.0 else (None, "")
    key = (
        str(speaker_id),
        ref_fp,
        round(weight, 3),
        disc_fp,
        round(local_weight, 3),
        emotion_key,
    )

    with _LOCK:
        cached = _TARGET_SE.get(key)
        if cached is not None:
            return cached

    tc = get_converter()
    embeddings = [e for e in (_embedding_from_path(tc, p) for p in paths) if e is not None]
    if not embeddings:
        return None

    averaged, info = _robust_average(embeddings)
    if averaged is None:
        return None
    if disc is not None and weight > 0.0:
        averaged = _blend_discriminative(averaged, disc, weight)
        info["discriminative_weight"] = round(weight, 3)
    if emotion_key and local_weight > 0.0:
        try:
            global _EMOTION_REFS
            if _EMOTION_REFS is None:
                from autodub.voices.identity_layer import EmotionMatchedRefs

                _EMOTION_REFS = EmotionMatchedRefs()
            indexed = _EMOTION_REFS.index(paths)
            local_paths = _EMOTION_REFS.select(indexed, emotion_key)
            local_embs = [
                e
                for e in (_embedding_from_path(tc, p) for p in local_paths)
                if e is not None
            ]
            local_avg, _local_info = _robust_average(local_embs)
            if local_avg is not None:
                averaged = _blend_discriminative(averaged, local_avg, local_weight)
                info["scene_local_weight"] = round(local_weight, 3)
                info["scene_local_clips"] = len(local_embs)
                info["emotion"] = emotion_key
        except Exception:
            _LOG.debug("scene-local reference adaptation failed", exc_info=True)
    info["speaker_id"] = str(speaker_id)
    info["reference_fingerprint"] = ref_fp
    info["reference_clips"] = len(paths)

    with _LOCK:
        _TARGET_SE[key] = averaged
        _TARGET_INFO[key] = info
    return averaged


def target_info(speaker_id: str, ref_wav: RefInput, **kwargs: Any) -> dict[str, Any]:
    """Diagnostics for the last :func:`get_target_se` call (empty when uncached)."""
    paths = _as_paths(ref_wav)
    if not paths:
        return {}
    weight = float(np.clip(kwargs.get("discriminative_weight", 0.0), 0.0, 1.0))
    local_weight = float(np.clip(kwargs.get("scene_local_weight", 0.0), 0.0, 1.0))
    emotion_key = str(kwargs.get("emotion") or "").strip().lower()
    voices_dir = kwargs.get("voices_dir")
    _disc, disc_fp = (
        _load_discriminative(Path(voices_dir) if voices_dir else paths[0].parent, speaker_id)
        if weight > 0.0
        else (None, "")
    )
    key = (
        str(speaker_id),
        _file_fingerprint(paths),
        round(weight, 3),
        disc_fp,
        round(local_weight, 3),
        emotion_key,
    )
    with _LOCK:
        return dict(_TARGET_INFO.get(key, {}))


# ---------------------------------------------------------------------------
# Conversion / candidate selection
# ---------------------------------------------------------------------------


def _cosine(a: Any, b: Any) -> float:
    import torch

    x = a.reshape(-1).float()
    y = b.reshape(-1).float()
    if x.numel() != y.numel():
        return -1.0
    x = x / torch.norm(x).clamp_min(1e-8)
    y = y / torch.norm(y).clamp_min(1e-8)
    return float(torch.dot(x, y).item())


def _tau_candidates(tau: float, best_of: int, tau_grid: Sequence[float] | None) -> list[float]:
    if tau_grid:
        values = [float(np.clip(t, 0.0, 1.0)) for t in tau_grid]
    else:
        n = int(np.clip(best_of, 1, MAX_BEST_OF))
        if n <= 1:
            values = [float(np.clip(tau, 0.0, 1.0))]
        else:
            center = float(np.clip(tau, 0.10, 0.80))
            spread = 0.18
            lo = max(0.02, center - spread)
            hi = min(0.92, center + spread)
            values = list(np.linspace(lo, hi, n))
    unique: list[float] = []
    for value in values:
        value = round(float(value), 4)
        if value not in unique:
            unique.append(value)
    return unique[:MAX_BEST_OF] or [float(np.clip(tau, 0.0, 1.0))]


def _record_conversion(stats: dict[str, Any]) -> None:
    _THREAD_STATS.last = stats


def last_conversion() -> dict[str, Any]:
    """Return clone diagnostics for the most recent conversion in this thread."""
    return dict(getattr(_THREAD_STATS, "last", {}) or {})


def convert_to_speaker(
    clip: np.ndarray,
    sr: int,
    speaker_id: str,
    ref_wav: RefInput,
    tau: float = DEFAULT_TAU,
    *,
    best_of: int = 1,
    verify: bool = False,
    min_similarity: float = 0.0,
    tau_grid: Sequence[float] | None = None,
    voices_dir: Path | None = None,
    discriminative_weight: float = 0.0,
    accent_flavour: float = 0.0,
    emotion: str | None = None,
    scene_local_weight: float = 0.0,
) -> np.ndarray | None:
    """Clone ``clip``'s timbre onto ``speaker_id``'s video voice.

    ``ref_wav`` may be one path or several clean reference clips.  When
    ``best_of`` > 1 (or ``tau_grid`` is supplied) several candidates are rendered
    and the one with the highest identity cosine to the target embedding wins.
    With ``verify`` a candidate below ``min_similarity`` is rejected and ``None``
    is returned so the caller can use the FIR fallback instead.

    ``accent_flavour`` (0..1) interpolates the *render* target between the real
    speaker embedding and the carrier's own embedding (AccentDial).  Candidate
    scoring still uses the unblended speaker target, so the reported identity is
    honest even when the accent dial is engaged.

    ``emotion`` + ``scene_local_weight`` adapt the reference centroid toward
    same-delivery reference clips (default 70/30 when the pipeline enables it).

    Returns audio resampled to ``sr``, or ``None`` on failure/rejection.
    """
    if clip is None or clip.size < int(MIN_EMBED_SAMPLES_SEC * sr):
        return None
    try:
        tc = get_converter()
        tgt_se = get_target_se(
            speaker_id,
            ref_wav,
            voices_dir=voices_dir,
            discriminative_weight=discriminative_weight,
            emotion=emotion,
            scene_local_weight=scene_local_weight,
        )
        if tgt_se is None:
            _record_conversion({"ok": False, "reason": "no_target_embedding"})
            return None

        p = _write_tmp(clip, sr)
        try:
            # The source embedding MUST come from the exact audio passed to convert():
            # voice_conversion uses sid_src in enc_q + the forward flow to factor the source
            # speaker OUT before applying the target. A stale/mismatched sid_src leaves a
            # variable amount of the carrier's own color in the output, so the timbre and pitch
            # flip line to line (and mid-line). Official OpenVoice extracts src_se per source.
            src_se = tc.extract_se([p])
            accent = float(np.clip(accent_flavour, 0.0, 1.0))
            render_se = _blend_discriminative(tgt_se, src_se, accent) if accent > 0 else tgt_se
            candidates = _tau_candidates(float(tau), int(best_of), tau_grid)
            ov_sr = int(tc.hps.data.sampling_rate)

            best_audio: np.ndarray | None = None
            best_score = -2.0
            best_tau = float(tau)
            scored = 0
            for cand_tau in candidates:
                try:
                    out = tc.convert(p, src_se, render_se, output_path=None, tau=float(cand_tau))
                    out = np.asarray(out, dtype=np.float32).flatten()
                except Exception:
                    _LOG.debug(
                        "OpenVoice candidate tau=%.3f failed for %s",
                        cand_tau,
                        speaker_id,
                        exc_info=True,
                    )
                    continue
                if out.size == 0:
                    continue
                score = -1.0
                emb = _embedding_from_samples(tc, out, ov_sr)
                if emb is not None:
                    score = _cosine(emb, tgt_se)
                    scored += 1
                if best_audio is None or score > best_score:
                    best_audio = out
                    best_score = float(score)
                    best_tau = float(cand_tau)
        finally:
            try:
                os.remove(p)
            except OSError:
                pass

        if best_audio is None or best_audio.size == 0:
            _record_conversion({"ok": False, "reason": "empty_output"})
            return None

        similarity = best_score if scored else None
        if verify and similarity is not None and similarity < float(min_similarity):
            _record_conversion(
                {
                    "ok": False,
                    "reason": "verification_failed",
                    "similarity": round(float(similarity), 4),
                    "min_similarity": round(float(min_similarity), 4),
                    "tau": best_tau,
                }
            )
            _LOG.info(
                "OpenVoice candidate rejected for %s: cosine %.3f < %.3f",
                speaker_id,
                similarity,
                min_similarity,
            )
            return None

        if int(sr) != ov_sr:
            import librosa

            best_audio = librosa.resample(
                best_audio, orig_sr=ov_sr, target_sr=int(sr)
            ).astype(np.float32)

        _record_conversion(
            {
                "ok": True,
                "similarity": None if similarity is None else round(float(similarity), 4),
                "tau": best_tau,
                "candidates": len(candidates),
                "scored": scored,
                "accent_flavour": round(accent, 3),
            }
        )
        return np.ascontiguousarray(best_audio, dtype=np.float32)
    except Exception:
        _LOG.warning("OpenVoice clone failed for %s", speaker_id, exc_info=True)
        _record_conversion({"ok": False, "reason": "exception"})
        return None


def reset_cache() -> None:
    """Clear cached embeddings/converter (used by tests / model reload)."""
    global _converter, _OPENVOICE_PATH_READY, _EMOTION_REFS
    with _LOCK:
        _converter = None
        _TARGET_SE.clear()
        _TARGET_INFO.clear()
        _DISC_CACHE.clear()
        _EMOTION_REFS = None
        _OPENVOICE_PATH_READY = False
    _THREAD_STATS.last = {}
