"""BurstWorker (M12): consent-gated GPU synthesis on a free Colab/Kaggle worker.

The laptop builds a signed job manifest (and reference clips only if the
VoicePassport allows ``cloud_burst``), the worker synthesizes per-segment WAVs
with a burst carrier, and the laptop re-verifies every returned artifact with
TrueScore before fitting it into the timeline. A manual zip file-shuttle is the
fallback when tunnels or provider ToS get in the way.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

BURST_USE = "cloud_burst"


def _secret() -> bytes:
    secret = os.environ.get("AUTODUB_BURST_SECRET", "").strip()
    if not secret:
        from autodub.voices.registry import get_signing_secret

        return get_signing_secret()
    return secret.encode("utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class BurstSegment:
    utt_id: str
    text: str
    lang: str
    window_sec: float
    speaker_id: str
    ref_clips: list[str] = field(default_factory=list)


@dataclass
class BurstJob:
    job_id: str
    engine: str
    segments: list[BurstSegment]
    created_unix: int = 0
    passport_id: str = ""
    allowed_uses: list[str] = field(default_factory=list)
    signature: str = ""

    def canonical(self) -> bytes:
        body = {
            "job_id": self.job_id,
            "engine": self.engine,
            "created_unix": self.created_unix,
            "passport_id": self.passport_id,
            "allowed_uses": sorted(self.allowed_uses),
            "segments": [
                {
                    "utt_id": s.utt_id,
                    "text": s.text,
                    "lang": s.lang,
                    "window_sec": round(s.window_sec, 4),
                    "speaker_id": s.speaker_id,
                    "ref_clips": sorted(s.ref_clips),
                }
                for s in self.segments
            ],
        }
        return json.dumps(body, sort_keys=True).encode("utf-8")

    def sign(self) -> None:
        self.signature = hmac.new(_secret(), self.canonical(), hashlib.sha256).hexdigest()

    def verify(self) -> bool:
        expected = hmac.new(_secret(), self.canonical(), hashlib.sha256).hexdigest()
        return bool(self.signature) and hmac.compare_digest(expected, self.signature)

    def to_dict(self) -> dict[str, Any]:
        return {
            **{k: v for k, v in asdict(self).items() if k != "segments"},
            "segments": [asdict(s) for s in self.segments],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BurstJob":
        return cls(
            job_id=str(data["job_id"]),
            engine=str(data["engine"]),
            segments=[BurstSegment(**s) for s in data.get("segments", [])],
            created_unix=int(data.get("created_unix", 0)),
            passport_id=str(data.get("passport_id", "")),
            allowed_uses=list(data.get("allowed_uses", [])),
            signature=str(data.get("signature", "")),
        )


def consent_allows_burst(allowed_uses: list[str]) -> bool:
    return BURST_USE in allowed_uses or "*" in allowed_uses


class BurstCarrier(Protocol):
    name: str

    def available(self) -> bool: ...

    def synthesize(self, text: str, lang: str, ref_wav: Path | None, window_sec: float) -> np.ndarray: ...


class ChatterboxEngine:
    name = "chatterbox-v3"

    def available(self) -> bool:
        try:
            import chatterbox  # type: ignore[import-not-found]  # noqa: F401
        except Exception:
            return False
        return True

    def synthesize(self, text: str, lang: str, ref_wav: Path | None, window_sec: float) -> np.ndarray:
        import torch  # local import: burst worker only
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # type: ignore[import-not-found]

        model = ChatterboxMultilingualTTS.from_pretrained(device="cuda" if torch.cuda.is_available() else "cpu")
        wav = model.generate(text, language_id=lang, audio_prompt_path=str(ref_wav) if ref_wav else None)
        return np.asarray(wav.squeeze().cpu().numpy(), dtype=np.float32)


class Qwen3TtsEngine:
    name = "qwen3-tts"

    def available(self) -> bool:
        try:
            import qwen_tts  # type: ignore[import-not-found]  # noqa: F401
        except Exception:
            return False
        return True

    def synthesize(self, text: str, lang: str, ref_wav: Path | None, window_sec: float) -> np.ndarray:
        raise NotImplementedError(
            "Qwen3-TTS adapter: install the qwen_tts package on the burst worker and plug its "
            "generate() API here (3-second voice cloning)."
        )


class IndexTtsEngine:
    name = "indextts-2.5"

    def available(self) -> bool:
        try:
            import indextts  # type: ignore[import-not-found]  # noqa: F401
        except Exception:
            return False
        return True

    def synthesize(self, text: str, lang: str, ref_wav: Path | None, window_sec: float) -> np.ndarray:
        raise NotImplementedError(
            "IndexTTS-2.5 adapter: native duration control would synthesize directly into the "
            "window, skipping L2/L3. Plug its infer() API here."
        )


ENGINES: dict[str, type] = {
    "chatterbox-v3": ChatterboxEngine,
    "qwen3-tts": Qwen3TtsEngine,
    "indextts-2.5": IndexTtsEngine,
}


def get_engine(name: str) -> BurstCarrier:
    cls = ENGINES.get(name)
    if cls is None:
        raise ValueError(f"Unknown burst engine '{name}' (have: {sorted(ENGINES)})")
    return cls()


@dataclass
class BurstResult:
    utt_id: str
    wav_path: str
    engine: str
    sample_rate: int
    sha256: str = ""


def run_burst_job(job: BurstJob, refs_dir: Path, out_dir: Path) -> list[BurstResult]:
    """Worker-side synthesis. Runs on the GPU host, never on the laptop hot path."""
    if not job.verify():
        raise PermissionError("burst job manifest signature is invalid")
    if not consent_allows_burst(job.allowed_uses):
        raise PermissionError(f"VoicePassport does not allow '{BURST_USE}'")
    engine = get_engine(job.engine)
    if not engine.available():
        raise RuntimeError(f"burst engine '{job.engine}' is not installed on this worker")
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[BurstResult] = []
    for seg in job.segments:
        ref = None
        if seg.ref_clips:
            ref = refs_dir / Path(seg.ref_clips[0]).name
            if not ref.is_file():
                ref = None
        audio = engine.synthesize(seg.text, seg.lang, ref, seg.window_sec)
        path = out_dir / f"{seg.utt_id}.wav"
        import soundfile as sf

        sf.write(str(path), np.asarray(audio, dtype=np.float32), 24000)
        results.append(
            BurstResult(seg.utt_id, str(path), engine.name, 24000, _sha256_file(path))
        )
    (out_dir / "burst_results.json").write_text(
        json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8"
    )
    return results


def verify_burst_results(bundle_dir: Path, manifest: BurstJob) -> dict[str, Any]:
    """Laptop-side verification: every WAV must exist and match its recorded hash."""
    results_path = bundle_dir / "burst_results.json"
    if not results_path.exists():
        return {"ok": False, "reason": "missing burst_results.json", "accepted": {}}
    expected_ids = {s.utt_id for s in manifest.segments}
    accepted: dict[str, str] = {}
    rejected: dict[str, str] = {}
    for row in json.loads(results_path.read_text(encoding="utf-8")):
        uid = str(row.get("utt_id", ""))
        path = bundle_dir / Path(str(row.get("wav_path", ""))).name
        if uid not in expected_ids:
            rejected[uid] = "not_in_manifest"
        elif not path.is_file():
            rejected[uid] = "missing_file"
        elif _sha256_file(path) != row.get("sha256"):
            rejected[uid] = "hash_mismatch"
        else:
            accepted[uid] = str(path)
    return {"ok": len(accepted) == len(expected_ids), "accepted": accepted, "rejected": rejected}


def make_bundle(job: BurstJob, refs: list[Path], out_zip: Path) -> Path:
    """File-shuttle fallback: job.json + permitted reference clips in one zip."""
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("job.json", json.dumps(job.to_dict(), indent=2))
        for ref in refs:
            if Path(ref).is_file():
                zf.write(ref, arcname=f"refs/{Path(ref).name}")
        zf.writestr(
            "README.txt",
            "AutoDub burst bundle. Only send this when the VoicePassport allows cloud_burst.\n"
            "Colab: unzip, then `python -m autodub.burst.worker --job job.json --refs refs --out out`.\n"
            "Return out/ zipped; the laptop verifies hashes and TrueScore before use.\n",
        )
    return out_zip


def unpack_bundle(bundle_zip: Path, dest: Path) -> tuple[BurstJob, Path]:
    """Extract a burst bundle with Zip Slip protection."""
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_zip) as zf:
        for name in zf.namelist():
            target = (dest / name).resolve()
            if not target.is_relative_to(dest.resolve()):
                raise ValueError(f"Zip Slip attempt: {name} escapes destination")
        zf.extractall(dest)
    job = BurstJob.from_dict(json.loads((dest / "job.json").read_text(encoding="utf-8")))
    return job, dest / "refs"
