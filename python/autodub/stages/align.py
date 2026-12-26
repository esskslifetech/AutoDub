"""Stage 4: Forced Alignment.

Preferred path: a CTC acoustic model (wav2vec2/MMS-style ONNX) aligned with a
real Viterbi pass over frame emissions. When the acoustic model or its vocab is
not installed, falls back to espeak-ng G2P with proportional weights refined by
the waveform RMS envelope. espeak is the fallback, never the source of truth.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from autodub.core.config import AutoDubConfig
from autodub.core.contracts import DubProject, Phoneme
from autodub.models.loader import ModelResidencyManager
from autodub.models.onnx_models import make_session, resolve_model
from autodub.utils.text import phonemize_ipa

_LOG = logging.getLogger(__name__)

_CTC_MODEL = ("ctc_aligner", "model.onnx", "aligner.onnx")
_CTC_VOCAB = ("ctc_aligner", "vocab.json", "tokens.json")


def ctc_viterbi_align(
    emissions: np.ndarray,
    tokens: list[int],
    blank: int = 0,
) -> list[tuple[int, int, int]]:
    """Forced alignment of a token sequence to CTC frame emissions.

    ``emissions`` is (frames x vocab) log-probabilities (or probabilities).
    Returns ``[(token, start_frame, end_frame_exclusive), ...]``.
    Standard CTC topology: blanks may repeat, a token may span frames and the
    same token twice needs at least one blank between.
    """
    logp = np.asarray(emissions, dtype=np.float64)
    if logp.ndim != 2:
        raise ValueError("emissions must be 2-D (frames x vocab)")
    if logp.min() >= 0.0 and np.allclose(logp.sum(axis=1), 1.0, atol=1e-2):
        # Already probabilities.
        logp = np.log(np.maximum(logp, 1e-12))
    elif not np.allclose(np.exp(logp).sum(axis=1), 1.0, atol=1e-2):
        # Raw logits: log-softmax.
        shifted = logp - logp.max(axis=1, keepdims=True)
        logp = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))

    t_frames = logp.shape[0]
    seq = [blank]
    for tok in tokens:
        seq.extend([int(tok), blank])
    s_len = len(seq)
    neg = -1e30
    dp = np.full((t_frames, s_len), neg, dtype=np.float64)
    back = np.zeros((t_frames, s_len), dtype=np.int8)

    dp[0, 0] = logp[0, seq[0]]
    if s_len > 1:
        dp[0, 1] = logp[0, seq[1]]
    for t in range(1, t_frames):
        for s in range(s_len):
            best, arg = dp[t - 1, s], 0
            if s >= 1 and dp[t - 1, s - 1] > best:
                best, arg = dp[t - 1, s - 1], 1
            if s >= 2 and seq[s] != blank and seq[s] != seq[s - 2] and dp[t - 1, s - 2] > best:
                best, arg = dp[t - 1, s - 2], 2
            dp[t, s] = best + logp[t, seq[s]]
            back[t, s] = arg

    end = s_len - 1
    if s_len > 1 and dp[t_frames - 1, s_len - 2] > dp[t_frames - 1, end]:
        end = s_len - 2
    path = [0] * t_frames
    state = end
    for t in range(t_frames - 1, -1, -1):
        path[t] = state
        state -= int(back[t, state])

    # Track token *occurrences* (state -> occurrence index) so repeated phonemes
    # (e.g. two /a/ in one word) get distinct spans instead of one merged span.
    spans: dict[int, list[int]] = {}
    for t, s in enumerate(path):
        if seq[s] == blank:
            continue
        occurrence = (s - 1) // 2
        if occurrence not in spans:
            spans[occurrence] = [t, t + 1]
        else:
            spans[occurrence][1] = t + 1
    return [(tokens[occ], s, e) for occ, (s, e) in sorted(spans.items())]


def _load_vocab(path: Path) -> dict[str, int] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if isinstance(raw, dict) and all(isinstance(v, int) for v in raw.values()):
        return {str(k): int(v) for k, v in raw.items()}
    return None


def _ctc_align_utterance(
    samples: np.ndarray,
    sample_rate: int,
    text: str,
    lang: str,
) -> list[tuple[str, float, float]] | None:
    """Align phonemes with a real CTC model if one is installed."""
    model_path = resolve_model(*_CTC_MODEL)
    vocab_path = resolve_model(*_CTC_VOCAB)
    if model_path is None or vocab_path is None:
        return None
    vocab = _load_vocab(vocab_path)
    if not vocab:
        return None
    ipa = phonemize_ipa(text, lang)
    if not ipa:
        return None
    # The aligner vocab is expected to be IPA-token based (MMS-style); unknown
    # phonemes are skipped rather than silently mapped to a random id.
    tokens = [vocab[p] for p in ipa if p in vocab]
    if not tokens:
        return None
    try:
        sess = make_session(model_path)
        wav = np.asarray(samples, dtype=np.float32)
        if sample_rate != 16000:
            n_out = int(round(len(wav) * 16000 / float(sample_rate)))
            wav = np.interp(np.linspace(0, len(wav) - 1, n_out), np.arange(len(wav)), wav).astype(np.float32)
        inp_name = sess.get_inputs()[0].name
        out = sess.run(None, {inp_name: wav[None, :]})
        emissions = np.asarray(out[0])
        if emissions.ndim == 3:
            emissions = emissions[0]
        spans = ctc_viterbi_align(emissions, tokens, blank=vocab.get("<blank>", 0))
        frame_sec = len(wav) / float(emissions.shape[0]) / 16000.0
        out_spans: list[tuple[str, float, float]] = []
        tok_iter = iter([p for p in ipa if p in vocab])
        for _tok, s_frame, e_frame in spans:
            sym = next(tok_iter, None)
            if sym is None:
                break
            out_spans.append((sym, s_frame * frame_sec, e_frame * frame_sec))
        return out_spans or None
    except Exception:
        _LOG.warning("CTC alignment failed; using espeak+RMS fallback", exc_info=True)
        return None


def _phoneme_intrinsic_weight(ipa_symbol: str) -> float:
    """Intrinsic duration weight: vowels and diphthongs are longer than stops."""
    vowels = set("aeiouɑɛɪɔʊəɜɐæøœyɯɤʌɒ")
    fricatives = set("sfvθðʃʒxzçɣχħ")
    if any(c in vowels for c in ipa_symbol):
        return 1.35 if len(ipa_symbol) > 1 else 1.15
    if any(c in fricatives for c in ipa_symbol):
        return 0.90
    return 0.70


def _rms_refine(
    spans: list[tuple[str, float, float]],
    samples: np.ndarray,
    sample_rate: int,
    frame_shift_ms: float = 10.0,
) -> list[tuple[str, float, float]]:
    """Snap internal boundaries to nearby low-energy valleys, keeping monotonic order."""
    if len(spans) < 2 or samples.size == 0:
        return spans
    hop = max(1, int(sample_rate * frame_shift_ms / 1000.0))
    n_frames = samples.size // hop
    if n_frames < 4:
        return spans
    frames = samples[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    search = max(1, int(40.0 / frame_shift_ms))
    refined = [spans[0]]
    for sym, start, end in spans[1:]:
        prev_sym, prev_start, prev_end = refined[-1]
        b_frame = int(round(start * 1000.0 / frame_shift_ms))
        lo = max(int(round(prev_start * 1000.0 / frame_shift_ms)) + 1, b_frame - search)
        hi = min(int(round(end * 1000.0 / frame_shift_ms)) - 1, b_frame + search)
        new_b = prev_end
        if hi > lo:
            valley = int(lo + np.argmin(rms[lo:hi]))
            new_b = valley * frame_shift_ms / 1000.0
        refined[-1] = (prev_sym, prev_start, max(prev_start + 0.01, new_b))
        refined.append((sym, max(prev_start + 0.01, new_b), end))
    return refined


def align_utterance_phonemes(
    text: str,
    start_sec: float,
    end_sec: float,
    lang: str = "en",
    samples: np.ndarray | None = None,
    sample_rate: int = 48000,
    frame_shift_ms: float = 10.0,
) -> list[Phoneme]:
    """Align phonemes for one utterance: CTC if available, espeak+RMS otherwise."""
    win_dur = max(0.02, end_sec - start_sec)
    spans: list[tuple[str, float, float]] | None = None
    offset = 0.0
    if samples is not None and samples.size > 0:
        ctc = _ctc_align_utterance(samples, sample_rate, text, lang)
        if ctc:
            spans = ctc
            offset = start_sec
    if spans is None:
        ipa_list = phonemize_ipa(text, lang)
        if not ipa_list:
            return []
        weights = [_phoneme_intrinsic_weight(p) for p in ipa_list]
        total_w = sum(weights)
        spans = []
        cursor = 0.0
        for idx, (ipa, w) in enumerate(zip(ipa_list, weights)):
            dur = win_dur * (w / total_w)
            p_end = win_dur if idx == len(ipa_list) - 1 else cursor + dur
            spans.append((ipa, cursor, p_end))
            cursor = p_end
        if samples is not None and samples.size > 0:
            spans = _rms_refine(spans, samples, sample_rate, frame_shift_ms)

    phonemes: list[Phoneme] = []
    for ipa, s_rel, e_rel in spans:
        phonemes.append(
            Phoneme(
                ipa=ipa,
                start=round(offset + s_rel, 4),
                end=round(offset + e_rel, 4),
            )
        )
    return phonemes


def run_align(
    project: DubProject,
    audio_samples: np.ndarray,
    config: AutoDubConfig,
) -> DubProject:
    """Populate phoneme-level IPA timings for every source utterance."""
    engine = str(config.get("align", "engine", "ctc-onnx"))
    g2p_backend = str(config.get("align", "g2p_backend", "espeak-ng"))
    if g2p_backend != "espeak-ng":
        _LOG.warning("g2p_backend '%s' is not implemented; using espeak-ng", g2p_backend)
    ModelResidencyManager.instance().acquire(
        "ctc-aligner" if engine.startswith("ctc") else "mfa-espeak"
    )
    src_lang = project.media.source_lang or "en"
    sr = int(project.media.sample_rate or 48000)
    frame_shift_ms = float(config.get("align", "frame_shift_ms", 10.0))

    for utt in project.utterances:
        del utt.phonemes[:]
        s0 = max(0, int(round(utt.start_sec * sr)))
        s1 = min(audio_samples.size, int(round(utt.end_sec * sr)))
        clip = audio_samples[s0:s1]
        aligned = align_utterance_phonemes(
            utt.text_src,
            utt.start_sec,
            utt.end_sec,
            src_lang,
            samples=clip,
            sample_rate=sr,
            frame_shift_ms=frame_shift_ms,
        )
        for ph in aligned:
            utt.phonemes.append(ph)
    return project
