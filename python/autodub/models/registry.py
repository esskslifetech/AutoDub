"""Model cards, quantization specs, and license metadata registry."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModelCard:
    model_id: str
    stage: str
    architecture: str
    quantization: str
    license: str
    commercial_ok: bool
    vram_mb: int
    supported_langs: list[str]
    description: str


MODEL_REGISTRY: dict[str, ModelCard] = {
    "silero-onnx": ModelCard(
        model_id="silero-onnx",
        stage="vad",
        architecture="Silero-VAD v5 ONNX",
        quantization="INT8",
        license="MIT",
        commercial_ok=True,
        vram_mb=32,
        supported_langs=["*"],
        description="Lightweight frame-level voice activity detector with C++ GapMap refinement.",
    ),
    "pyannote-3.1": ModelCard(
        model_id="pyannote-3.1",
        stage="diarize",
        architecture="pyannote/speaker-diarization-3.1",
        quantization="FP16",
        license="MIT",
        commercial_ok=True,
        vram_mb=512,
        supported_langs=["*"],
        description="Speaker segmentation and agglomerative embedding clustering.",
    ),
    "faster-whisper-large-v3": ModelCard(
        model_id="faster-whisper-large-v3",
        stage="asr",
        architecture="Whisper large-v3 (CTranslate2)",
        quantization="INT8_FLOAT16",
        license="MIT",
        commercial_ok=True,
        vram_mb=2800,
        supported_langs=["*"],
        description="High-speed CTranslate2 ASR with word-level timestamps and confidence scores.",
    ),
    "mfa-espeak": ModelCard(
        model_id="mfa-espeak",
        stage="align",
        architecture="Montreal Forced Aligner + espeak-ng G2P",
        quantization="FP32",
        license="MIT / GPL-3.0",
        commercial_ok=True,
        vram_mb=256,
        supported_langs=["*"],
        description="Phoneme-level IPA boundary alignment required for L2 duration control.",
    ),
    "nllb-200-3.3b": ModelCard(
        model_id="nllb-200-3.3b",
        stage="translate",
        architecture="Meta NLLB-200 3.3B (CTranslate2)",
        quantization="INT8",
        license="CC-BY-NC-4.0 / Custom",
        commercial_ok=False,
        vram_mb=3600,
        supported_langs=["en", "hi", "es", "fr", "de", "ja", "zh", "ar", "pt", "ko", "id", "ta", "te", "bn"],
        description="200-language neural machine translation with length-constrained beam search.",
    ),
    "seamlessm4t-v2": ModelCard(
        model_id="seamlessm4t-v2",
        stage="translate",
        architecture="SeamlessM4T-v2 Large",
        quantization="FP16",
        license="CC-BY-NC-4.0",
        commercial_ok=False,
        vram_mb=4200,
        supported_langs=["en", "hi", "es", "fr", "de", "ja", "zh", "ar", "pt", "ko", "id", "ta", "te", "bn"],
        description="Expressive speech-aware translation engine.",
    ),
    "ecapa-tdnn": ModelCard(
        model_id="ecapa-tdnn",
        stage="voiceprint",
        architecture="SpeechBrain ECAPA-TDNN (VoxCeleb)",
        quantization="FP16",
        license="Apache-2.0",
        commercial_ok=True,
        vram_mb=256,
        supported_langs=["*"],
        description="256-d L2-normalized speaker verification and voiceprint extractor.",
    ),
    "xtts-v2": ModelCard(
        model_id="xtts-v2",
        stage="tts",
        architecture="Coqui XTTS-v2 Multi-lingual Clone",
        quantization="FP16",
        license="CPML / Commercial",
        commercial_ok=True,
        vram_mb=2400,
        supported_langs=["en", "hi", "es", "fr", "de", "ja", "zh", "ar", "pt", "ko", "id", "ta", "te", "bn"],
        description="Cross-lingual few-shot voice cloning TTS conditioned on speaker embedding.",
    ),
    "styletts2": ModelCard(
        model_id="styletts2",
        stage="tts",
        architecture="StyleTTS 2 w/ Style Diffusion",
        quantization="FP16",
        license="MIT",
        commercial_ok=True,
        vram_mb=1800,
        supported_langs=["en"],
        description="Human-level English TTS with explicit phoneme duration predictor.",
    ),
    "f5-tts": ModelCard(
        model_id="f5-tts",
        stage="tts",
        architecture="F5-TTS Flow Matching DiT",
        quantization="FP16 / TensorRT",
        license="MIT",
        commercial_ok=True,
        vram_mb=2100,
        supported_langs=["en", "zh", "id", "ja", "ko", "es", "fr", "de", "hi"],
        description="Fast zero-shot flow-matching TTS with explicit duration control.",
    ),
    "demucs-htdemucs": ModelCard(
        model_id="demucs-htdemucs",
        stage="mix",
        architecture="Hybrid Transformer Demucs v4",
        quantization="FP16",
        license="MIT",
        commercial_ok=True,
        vram_mb=1500,
        supported_langs=["*"],
        description="Vocal vs. background/ambience stem separation.",
    ),
    "audioseal": ModelCard(
        model_id="audioseal",
        stage="safety",
        architecture="AudioSeal Localized Watermarking",
        quantization="FP32",
        license="MIT",
        commercial_ok=True,
        vram_mb=128,
        supported_langs=["*"],
        description="Sample-level localized synthetic speech watermarking and detection.",
    ),
}


def _card(
    model_id: str,
    stage: str,
    license: str,
    commercial_ok: bool,
    vram_mb: int,
    architecture: str = "",
    langs: tuple[str, ...] = ("*",),
    quantization: str = "INT8",
    description: str = "",
) -> ModelCard:
    return ModelCard(
        model_id=model_id,
        stage=stage,
        architecture=architecture or model_id,
        quantization=quantization,
        license=license,
        commercial_ok=commercial_ok,
        vram_mb=vram_mb,
        supported_langs=list(langs),
        description=description or architecture or model_id,
    )


# v2 TrueScene stack. Licenses drive the commercial-profile lint.
MODEL_REGISTRY.update(
    {
        "silero-vad-v5": _card("silero-vad-v5", "vad", "MIT", True, 2, "Silero VAD v5 ONNX"),
        "pyannote-segmentation-3": _card(
            "pyannote-segmentation-3", "diarize", "MIT", True, 40, "pyannote segmentation-3.0 ONNX"
        ),
        "campplus": _card("campplus", "diarize", "Apache-2.0", True, 28, "CAM++ speaker embeddings"),
        "faster-whisper-large-v3-turbo": _card(
            "faster-whisper-large-v3-turbo", "asr", "MIT", True, 1600,
            "Whisper large-v3-turbo (CTranslate2)", quantization="INT8",
        ),
        "ctc-aligner": _card(
            "ctc-aligner", "align", "CC-BY-NC-4.0", False, 700, "wav2vec2/MMS CTC forced aligner",
            description="Phoneme boundaries; non-commercial weights, commercial profile uses per-language aligners.",
        ),
        "pocket-tts": _card(
            "pocket-tts", "tts", "CC-BY-4.0", True, 180, "Pocket TTS 100M",
            langs=("en", "es", "fr", "de", "pt", "hi", "ja", "zh", "ko", "ar", "id"),
            description="100M CPU real-time zero-shot cloning carrier.",
        ),
        "kokoro-82m": _card(
            "kokoro-82m", "tts", "Apache-2.0", True, 140, "Kokoro 82M",
            langs=("en", "hi", "ja", "zh", "es", "fr", "pt"),
            description="StyleTTS2-family carrier exposing a phoneme duration predictor.",
        ),
        "piper": _card("piper", "tts", "MIT", True, 60, "Piper VITS", langs=("ar", "id", "ta", "te", "bn")),
        "melo-tts": _card("melo-tts", "tts", "MIT", True, 120, "MeloTTS", langs=("ko", "en", "ja", "zh")),
        "openvoice-v2": _card("openvoice-v2", "identity", "MIT", True, 180, "OpenVoice V2 tone-color converter"),
        "tcc-onnx": _card("tcc-onnx", "identity", "MIT", True, 160, "Tone-color converter exported to ONNX"),
        "emotion2vec": _card("emotion2vec", "emotion", "Apache-2.0", True, 90, "emotion2vec embedding"),
        "dnsmos": _card("dnsmos", "qc", "MIT", True, 40, "DNSMOS P.835 ONNX"),
        "semantic-embedder": _card(
            "semantic-embedder", "qc", "Apache-2.0", True, 120, "MiniLM-class multilingual sentence embedder"
        ),
        "mdx-net": _card(
            "mdx-net", "mix", "Checkpoint-specific", False, 900, "MDX-Net vocal separation ONNX",
            description="Weights vary per checkpoint; commercial profile must pin a permissive one.",
        ),
        "face-landmarker": _card("face-landmarker", "liplock", "Apache-2.0", True, 20, "MediaPipe FaceLandmarker"),
        "nllb-200-distilled-600M": _card(
            "nllb-200-distilled-600M", "translate", "CC-BY-NC-4.0", False, 900, "NLLB-200 distilled 600M",
        ),
        "opus-mt": _card("opus-mt", "translate", "Apache-2.0", True, 80, "Marian OPUS-MT"),
        "qwen3-1.7b-q4": _card("qwen3-1.7b-q4", "director", "Apache-2.0", True, 1100, "Qwen3-1.7B Instruct GGUF Q4"),
        "qwen3-4b-q4": _card("qwen3-4b-q4", "director", "Apache-2.0", True, 2600, "Qwen3-4B Instruct GGUF Q4"),
        "chatterbox-v3": _card(
            "chatterbox-v3", "tts", "MIT", True, 1500, "Chatterbox Multilingual V3 (pinned, burst only)",
            langs=("en", "hi", "ar", "ko", "ja", "zh", "es", "fr", "de", "pt", "id"),
            description="Archived weights, MIT; pinned and vendored for the burst tier.",
        ),
        "qwen3-tts-1.7b": _card(
            "qwen3-tts-1.7b", "tts", "Apache-2.0", True, 2200, "Qwen3-TTS 1.7B", quantization="FP16"
        ),
        "indextts-2.5": _card(
            "indextts-2.5", "tts", "Apache-2.0", True, 2000, "IndexTTS-2.5",
            langs=("zh", "en", "ja", "es"),
            description="Native duration control: can synthesize into the window, skipping L2/L3.",
        ),
    }
)


def list_model_cards() -> list[dict[str, Any]]:
    return [asdict(card) for card in MODEL_REGISTRY.values()]


def validate_license_profile(model_ids: list[str], license_profile: str) -> list[str]:
    """Return model ids that a commercial profile must not use (empty = clean)."""
    if license_profile != "commercial":
        return []
    blocked: list[str] = []
    for model_id in model_ids:
        card = MODEL_REGISTRY.get(model_id)
        if card is not None and not card.commercial_ok:
            blocked.append(model_id)
    return blocked


def get_model_card(model_id: str) -> ModelCard:
    if model_id not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model_id '{model_id}'. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[model_id]
