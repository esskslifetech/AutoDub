"""MeaningGuard: reject translations that fit the window but lose the point.

Back-translates each candidate and scores semantic similarity against the
source. When a multilingual sentence-embedder ONNX model is installed the score
is a real embedding cosine (gate 0.85). Without it, a clearly-labelled lexical
proxy is used (gate from ``translate.meaning_min_similarity``); the method is
always reported, never disguised as an embedding score.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from autodub.core.config import AutoDubConfig
from autodub.models.onnx_models import make_session, resolve_model
from autodub.stages.translate import TranslationBackend, get_translation_backend
from autodub.utils.text import normalize_text

_LOG = logging.getLogger(__name__)

EMBEDDER_MODEL = ("semantic_embedder", "model.onnx", "embedder.onnx")
EMBEDDER_TOKENIZER = ("semantic_embedder", "tokenizer.json")
SEMANTIC_GATE = 0.85
LEXICAL_GATE = 0.55


@dataclass(frozen=True)
class MeaningVerdict:
    accepted: bool
    similarity: float
    method: str
    back_translation: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "accepted": bool(self.accepted),
            "similarity": round(float(self.similarity), 4),
            "method": self.method,
            "back_translation": self.back_translation,
        }


def _char_ngrams(text: str, n: int = 3) -> dict[str, int]:
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    counts: dict[str, int] = {}
    padded = f" {cleaned} "
    for i in range(max(0, len(padded) - n + 1)):
        gram = padded[i : i + n]
        counts[gram] = counts.get(gram, 0) + 1
    return counts


def lexical_similarity(a: str, b: str) -> float:
    """Char-trigram + word-overlap cosine; 0..1. A proxy, not a semantic score."""
    if not a.strip() or not b.strip():
        return 0.0
    ga, gb = _char_ngrams(a), _char_ngrams(b)
    dot = sum(v * gb.get(k, 0) for k, v in ga.items())
    na = float(np.sqrt(sum(v * v for v in ga.values())))
    nb = float(np.sqrt(sum(v * v for v in gb.values())))
    char_cos = dot / max(1e-9, na * nb)
    wa, wb = set(a.lower().split()), set(b.lower().split())
    word_jac = len(wa & wb) / max(1, len(wa | wb))
    return float(np.clip(0.65 * char_cos + 0.35 * word_jac, 0.0, 1.0))


class MeaningGuard:
    """Hard gate on meaning; length fitting happens only after it passes."""

    def __init__(
        self,
        config: AutoDubConfig,
        backend: TranslationBackend | None = None,
    ) -> None:
        self.config = config
        self.backend = backend or get_translation_backend(config)
        self.enabled = bool(config.get("translate", "meaning_guard", True))
        self.min_similarity = float(
            config.get("translate", "meaning_min_similarity", LEXICAL_GATE)
        )
        self._session: Any | None = None
        self._session_checked = False
        self._tokenizer: Any | None = None
        self._bt_cache: dict[tuple[str, str], str] = {}

    # -- optional semantic embedder -------------------------------------
    def _get_embedder(self) -> tuple[Any, Any] | None:
        if self._session_checked:
            return (self._session, self._tokenizer) if self._session is not None else None
        self._session_checked = True
        model_path = resolve_model(*EMBEDDER_MODEL)
        tokenizer_path = resolve_model(*EMBEDDER_TOKENIZER)
        if model_path is None or tokenizer_path is None:
            return None
        try:
            from tokenizers import Tokenizer  # type: ignore[import-not-found]

            self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
            self._session = make_session(model_path)
        except Exception:
            _LOG.warning("semantic embedder unavailable; using lexical proxy", exc_info=True)
            self._session, self._tokenizer = None, None
        return (self._session, self._tokenizer) if self._session is not None else None

    def _embed_similarity(self, a: str, b: str) -> tuple[float, str] | None:
        models = self._get_embedder()
        if models is None:
            return None
        session, tokenizer = models
        try:
            enc = tokenizer.encode_batch([a, b])
            ids = np.zeros((2, max(len(e.ids) for e in enc)), dtype=np.int64)
            mask = np.zeros_like(ids)
            for row, e in enumerate(enc):
                ids[row, : len(e.ids)] = e.ids
                mask[row, : len(e.ids)] = e.attention_mask
            input_names = {i.name for i in session.get_inputs()}
            feed = {"input_ids": ids}
            if "attention_mask" in input_names:
                feed["attention_mask"] = mask
            out = session.run(None, feed)[0]
            emb = np.asarray(out, dtype=np.float32)
            if emb.ndim == 3:  # mean-pool token embeddings
                emb = (emb * mask[..., None]).sum(axis=1) / np.maximum(1, mask.sum(axis=1, keepdims=True))
            norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
            emb = emb / norms
            return float(np.clip(np.dot(emb[0], emb[1]), -1.0, 1.0)), "semantic_embedding"
        except Exception:
            _LOG.debug("semantic similarity failed", exc_info=True)
            return None

    # -- public API ------------------------------------------------------
    def _back_translate(self, text: str, lang: str) -> str:
        if lang == "en" or not text.strip():
            return text
        key = (text, lang)
        if key in self._bt_cache:
            return self._bt_cache[key]
        out = self.backend.translate_batch([text], lang, "en")
        result = normalize_text(out[0] if out else text)
        self._bt_cache[key] = result
        return result

    def evaluate(self, source: str, candidate: str, lang: str) -> MeaningVerdict:
        source_n = normalize_text(source)
        cand_n = normalize_text(candidate)
        if not cand_n:
            return MeaningVerdict(False, 0.0, "empty", "")
        if lang == "en" or source_n.lower() == cand_n.lower():
            return MeaningVerdict(True, 1.0, "identical", cand_n)
        back = self._back_translate(cand_n, lang)
        semantic = self._embed_similarity(source_n, back)
        if semantic is not None:
            sim, method = semantic
            gate = max(self.min_similarity, SEMANTIC_GATE)
        else:
            sim, method = lexical_similarity(source_n, back), "lexical_proxy"
            gate = self.min_similarity
        return MeaningVerdict(sim >= gate, sim, method, back)

    def accepts(self, source: str, candidate: str, lang: str) -> bool:
        """Callable for the L1 length-fit gate."""
        if not self.enabled:
            return True
        return self.evaluate(source, candidate, lang).accepted
