"""CarrierBus: one interface over CPU-native TTS carriers.

Carriers produce the *carrier* voice; identity is applied on top by the
IdentityLayer, so a carrier never needs native cloning to be useful.

Local carriers are ONNX (sherpa-onnx: Pocket TTS, Kokoro, Piper/VITS, MeloTTS).
The Edge cloud voice is kept only as an explicit "cloud preview" carrier and is
never the identity path. When no neural carrier model is installed the bus
falls back to the espeak preview so the pipeline still runs offline.
"""

from __future__ import annotations

import functools
import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import yaml

from autodub.core.config import CONFIGS_DIR
from autodub.models.onnx_models import models_dir
from autodub.utils.lang import normalize_lang_code

_LOG = logging.getLogger(__name__)


class CarrierUnavailable(RuntimeError):
    """Raised when a carrier's runtime or model files are not installed."""


@dataclass
class CarrierRequest:
    text: str
    lang: str
    window_sec: float = 0.0
    rate: float = 1.0
    pitch_hz: float = 0.0
    speaker_id: str = ""
    register: float = 1.0
    emotion: str = "neutral"


@dataclass
class CarrierResult:
    audio: np.ndarray
    sample_rate: int
    engine: str
    used_l2: bool = False
    phoneme_durations_ms: list[float] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


@functools.lru_cache(maxsize=1)
def load_carrier_matrix() -> dict[str, Any]:
    path = CONFIGS_DIR / "carriers.yaml"
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


class BaseCarrier:
    name = "base"
    is_neural = False

    def available(self) -> bool:
        return False

    def synthesize(self, req: CarrierRequest) -> CarrierResult:
        raise CarrierUnavailable(f"Carrier '{self.name}' cannot synthesize")


class EspeakPreviewCarrier(BaseCarrier):
    """Offline preview voice. Never presented as the identity carrier."""

    name = "espeak-preview"

    def available(self) -> bool:
        return bool(shutil.which("espeak-ng") or shutil.which("espeak"))

    def synthesize(self, req: CarrierRequest) -> CarrierResult:
        exe = shutil.which("espeak-ng") or shutil.which("espeak")
        if not exe:
            raise CarrierUnavailable("espeak-ng is not installed")
        try:
            from autodub.utils.lang import get_lang_metadata

            voice = str(get_lang_metadata(req.lang).get("espeak_voice", "en-us"))
        except Exception:
            voice = "en-us"
        wpm = int(np.clip(round(165.0 * float(req.rate)), 120, 240))
        pitch = int(np.clip(round((req.pitch_hz - 75.0) / 2.2), 18, 88)) if req.pitch_hz > 0 else 50
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            subprocess.run(
                [exe, "-v", voice, "-s", str(wpm), "-p", str(pitch), "-w", str(tmp_path), req.text],
                capture_output=True,
                check=True,
                timeout=20,
            )
            audio, sr = sf.read(str(tmp_path), dtype="float32")
        finally:
            tmp_path.unlink(missing_ok=True)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        return CarrierResult(np.asarray(audio, dtype=np.float32), int(sr), self.name)


class SherpaTtsCarrier(BaseCarrier):
    """ONNX carrier through sherpa-onnx (Kokoro / Piper-VITS / Pocket / MeloTTS)."""

    is_neural = True

    def __init__(self, engine: str, model_dir: str, voice: str = "") -> None:
        self.name = engine
        self.model_dir = model_dir
        self.voice_id = voice

    def _model_root(self) -> Path:
        return models_dir() / self.model_dir

    def available(self) -> bool:
        try:
            import sherpa_onnx  # noqa: F401
        except Exception:
            return False
        root = self._model_root()
        if not root.is_dir():
            return False
        has_model = any(root.rglob("*.onnx"))
        has_tokens = any(root.rglob("tokens.txt"))
        return bool(has_model and has_tokens)

    def _first(self, *names: str) -> str:
        root = self._model_root()
        for name in names:
            hits = sorted(root.rglob(name))
            if hits:
                return str(hits[0])
        return ""

    def _build_tts(self) -> Any:
        import sherpa_onnx

        root = self._model_root()
        tokens = self._first("tokens.txt")
        data_dir = str(next((p for p in root.rglob("dict")), root))
        model = self._first("model.onnx", "*.onnx")
        engine = self.name.lower()

        if "kokoro" in engine:
            kokoro = sherpa_onnx.OfflineTtsKokoroModelConfig(
                model=model,
                voices=self._first("voices.bin", "voices.txt"),
                tokens=tokens,
                data_dir=data_dir,
            )
            cfg = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(kokoro=kokoro, num_threads=2),
            )
        elif "piper" in engine or "vits" in engine or "melo" in engine:
            vits = sherpa_onnx.OfflineTtsVitsModelConfig(
                model=model,
                tokens=tokens,
                data_dir=data_dir,
                lexicon=self._first("lexicon.txt"),
            )
            cfg = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(vits=vits, num_threads=2),
            )
        else:
            # Pocket TTS and other families: use whatever TTS model config the
            # installed sherpa-onnx release exposes with a matching attribute.
            model_cfg = sherpa_onnx.OfflineTtsModelConfig()
            matched = False
            for attr in ("pocket", "matcha", "kokoro", "vits"):
                if hasattr(model_cfg, attr) and hasattr(sherpa_onnx, f"OfflineTts{attr.title()}ModelConfig"):
                    cls = getattr(sherpa_onnx, f"OfflineTts{attr.title()}ModelConfig")
                    setattr(model_cfg, attr, cls(model=model, tokens=tokens, data_dir=data_dir))
                    matched = True
                    break
            if not matched:
                raise CarrierUnavailable(
                    f"sherpa-onnx release does not expose a config for carrier '{self.name}'"
                )
            cfg = sherpa_onnx.OfflineTtsConfig(model=model_cfg)
        if not cfg.validate():
            raise CarrierUnavailable(f"invalid sherpa-onnx TTS config for {root}")
        return sherpa_onnx.OfflineTts(cfg)

    def synthesize(self, req: CarrierRequest) -> CarrierResult:
        try:
            tts = self._build_tts()
        except CarrierUnavailable:
            raise
        except Exception as exc:
            raise CarrierUnavailable(f"sherpa-onnx carrier failed: {exc}") from exc
        sid = 0
        if self.voice_id:
            try:
                sid = int(self.voice_id)
            except ValueError:
                sid = 0
        audio = tts.generate(req.text, sid=sid, speed=max(0.5, min(2.0, float(req.rate))))
        samples = np.asarray(audio.samples, dtype=np.float32)
        return CarrierResult(samples, int(audio.sample_rate), self.name)


class EdgePreviewCarrier(BaseCarrier):
    """Cloud preview only: fast, no cloning, never the identity path."""

    name = "edge-preview"

    def available(self) -> bool:
        try:
            import edge_tts  # noqa: F401
        except Exception:
            return False
        return True

    def synthesize(self, req: CarrierRequest) -> CarrierResult:
        raise CarrierUnavailable(
            "edge-preview is a cloud carrier; use the neural preview path in stages/tts.py"
        )


class CarrierBus:
    """Selects the best available local carrier per language, with fallbacks."""

    def __init__(self, matrix: dict[str, Any] | None = None) -> None:
        self.matrix = matrix if matrix is not None else load_carrier_matrix()
        self._cache: dict[str, BaseCarrier] = {}

    @classmethod
    def from_config(cls, config: Any = None) -> "CarrierBus":
        return cls()

    def _spec_for(self, lang: str, tier: str = "local") -> dict[str, Any]:
        langs = self.matrix.get("languages", {}) if isinstance(self.matrix, dict) else {}
        entry = langs.get(normalize_lang_code(lang), {}) or {}
        return dict(entry.get(tier, {}) or {})

    def candidates(self, lang: str, tier: str = "local") -> list[BaseCarrier]:
        spec = self._spec_for(lang, tier)
        out: list[BaseCarrier] = []
        engine = str(spec.get("engine", "")).strip()
        if engine:
            out.append(SherpaTtsCarrier(engine, str(spec.get("model_dir", engine)), str(spec.get("voice", ""))))
        out.append(EspeakPreviewCarrier())
        return out

    def carrier_for(self, lang: str, tier: str = "local") -> BaseCarrier:
        key = f"{normalize_lang_code(lang)}::{tier}"
        if key in self._cache:
            return self._cache[key]
        for cand in self.candidates(lang, tier):
            if cand.available():
                self._cache[key] = cand
                return cand
        raise CarrierUnavailable(f"no carrier available for language '{lang}'")

    def synthesize(self, req: CarrierRequest, tier: str = "local") -> CarrierResult:
        carrier = self.carrier_for(req.lang, tier)
        return carrier.synthesize(req)

    def status(self) -> dict[str, str]:
        langs = self.matrix.get("languages", {}) if isinstance(self.matrix, dict) else {}
        out: dict[str, str] = {}
        for lang in langs:
            try:
                out[lang] = self.carrier_for(lang).name
            except CarrierUnavailable:
                out[lang] = "unavailable"
        return out
