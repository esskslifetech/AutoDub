"""SceneDirector: scene-aware, register-aware translation direction.

Three layers:
  1. scene graph  - utterances grouped into scenes (gap > 4 s), summarized once
  2. character bible - per-speaker register/catchphrases/relationship notes
  3. per-line intent tags preserved as constraints during candidate generation

The LLM backend is optional (llama.cpp Qwen3). Without it a deterministic
director still builds scenes, intents and register-aware candidates, so the
pipeline never silently degrades to a single literal translation.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from autodub.core.config import AutoDubConfig
from autodub.core.contracts import DubProject, Utterance
from autodub.stages.translate import (
    TranslationBackend,
    generate_translation_candidates,
    get_translation_backend,
)

_LOG = logging.getLogger(__name__)

SCENE_GAP_SEC = 4.0
INTENT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("sarcasm", re.compile(r"\b(yeah,? right|great idea|sure,? sure|thanks a lot|nice job)\b", re.I)),
    ("threat", re.compile(r"\b(or else|you'll regret|last warning|don't make me|shut up)\b", re.I)),
    ("plea", re.compile(r"\b(please|i'm begging|help me|just let me)\b", re.I)),
    ("joke", re.compile(r"\b(haha|lol|funny|kidding)\b", re.I)),
    ("exposition", re.compile(r"\b(because|therefore|which means|the reason)\b", re.I)),
]
QUESTION_RE = re.compile(r"[?؟]\s*$")


@dataclass
class CharacterBibleEntry:
    speaker_id: str
    register: float = 0.5  # 0 = formal, 1 = street
    catchphrases: list[str] = field(default_factory=list)
    relationship: str = ""
    pronoun_formality: str = "auto"


@dataclass
class Scene:
    scene_id: str
    utterance_ids: list[str]
    speaker_ids: list[str]
    summary: str = ""


class DirectorBackend(Protocol):
    name: str

    def summarize_scene(self, lines: list[str]) -> str: ...

    def tag_intent(self, line: str, context: str) -> str: ...


class LlamaCppDirector:
    """Qwen3 GGUF via llama.cpp CLI (cinema profile)."""

    name = "llama.cpp"

    def __init__(self, model_path: str | Path, threads: int = 2, threads_batch: int = 4) -> None:
        self.model_path = Path(model_path)
        self.threads = threads
        self.threads_batch = threads_batch
        self._exe = shutil.which("llama-cli") or shutil.which("llama")

    def available(self) -> bool:
        return bool(self._exe) and self.model_path.is_file()

    def _complete(self, prompt: str, max_tokens: int = 160) -> str:
        if not self.available():
            raise RuntimeError("llama.cpp director backend is not installed")
        cmd = [
            str(self._exe), "-m", str(self.model_path), "-p", prompt,
            "-n", str(max_tokens), "--temp", "0.3", "-t", str(self.threads),
            "-tb", str(self.threads_batch), "--no-display-prompt",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"llama.cpp failed: {proc.stderr[-400:]}")
        return proc.stdout.strip()

    def summarize_scene(self, lines: list[str]) -> str:
        joined = "\n".join(f"- {ln}" for ln in lines[:40])
        prompt = (
            "Summarize this dialogue scene in one short sentence: who wants what, "
            "what is the tension, who interrupts whom. Keep names.\n" + joined + "\nSummary:"
        )
        return self._complete(prompt, max_tokens=80).splitlines()[0][:300]

    def tag_intent(self, line: str, context: str) -> str:
        prompt = (
            f"Scene context: {context}\nLine: {line}\n"
            "Classify the intent of the line as exactly one word among: "
            "sarcasm, threat, plea, joke, exposition, question, statement. Answer with the word only."
        )
        out = self._complete(prompt, max_tokens=8).strip().lower()
        return out.split()[0] if out else "statement"


class DeterministicDirector:
    """Offline director: heuristics for scenes/intents, lexicon for register."""

    name = "deterministic"

    def summarize_scene(self, lines: list[str]) -> str:
        speakers = len(lines)
        questions = sum(1 for ln in lines if QUESTION_RE.search(ln))
        short = " ".join(lines)[:160]
        tension = "rising" if questions >= max(1, speakers // 3) else "steady"
        return f"{speakers} lines, {questions} questions, tension {tension}: {short}"

    def tag_intent(self, line: str, context: str) -> str:
        if QUESTION_RE.search(line):
            return "question"
        for tag, pattern in INTENT_PATTERNS:
            if pattern.search(line):
                return tag
        return "statement"


def build_scenes(project: DubProject, backend: DirectorBackend) -> list[Scene]:
    """Group utterances into scenes by gap > 4 s; summarize each once."""
    scenes: list[Scene] = []
    current: list[Utterance] = []
    prev_end = -1.0
    for utt in project.utterances:
        if current and (float(utt.start_sec) - prev_end) > SCENE_GAP_SEC:
            scenes.append(_finish_scene(len(scenes), current, backend))
            current = []
        current.append(utt)
        prev_end = float(utt.end_sec)
    if current:
        scenes.append(_finish_scene(len(scenes), current, backend))
    return scenes


def _finish_scene(index: int, utts: list[Utterance], backend: DirectorBackend) -> Scene:
    lines = [u.text_src for u in utts if u.text_src.strip()]
    summary = backend.summarize_scene(lines) if lines else ""
    return Scene(
        scene_id=f"scene_{index:03d}",
        utterance_ids=[u.utt_id for u in utts],
        speaker_ids=sorted({u.speaker_id for u in utts if u.speaker_id}),
        summary=summary,
    )


def draft_character_bible(project: DubProject) -> dict[str, CharacterBibleEntry]:
    """Auto-draft register/catchphrases per speaker from the transcript (UI-editable)."""
    bible: dict[str, CharacterBibleEntry] = {}
    by_speaker: dict[str, list[str]] = {}
    for utt in project.utterances:
        if utt.text_src.strip():
            by_speaker.setdefault(utt.speaker_id or "unknown", []).append(utt.text_src)
    for spk, lines in by_speaker.items():
        words = [len(ln.split()) for ln in lines]
        mean_words = float(sum(words)) / max(1, len(words))
        contractions = sum(1 for ln in lines if re.search(r"\w'\w", ln))
        # Short, contraction-heavy lines read as informal; long clean lines as formal.
        register = 0.55 + 0.25 * (contractions / max(1, len(lines))) - 0.02 * max(0.0, mean_words - 10)
        counts: dict[str, int] = {}
        for ln in lines:
            toks = ln.lower().split()
            for k in range(len(toks) - 2):
                gram = " ".join(toks[k : k + 3])
                counts[gram] = counts.get(gram, 0) + 1
        catchphrases = [g for g, c in sorted(counts.items(), key=lambda kv: -kv[1]) if c >= 2][:3]
        bible[spk] = CharacterBibleEntry(
            speaker_id=spk,
            register=float(min(1.0, max(0.0, register))),
            catchphrases=catchphrases,
        )
    return bible


class SceneDirector:
    """Coordinates scene summaries, character bible and intent tags."""

    def __init__(
        self,
        config: AutoDubConfig,
        backend: DirectorBackend | None = None,
        translation_backend: TranslationBackend | None = None,
        glossary: dict[str, str] | None = None,
    ) -> None:
        self.config = config
        self.glossary = dict(glossary or {})
        self.translation_backend = translation_backend or get_translation_backend(config)
        self.backend = backend or self._build_backend(config)
        self.scenes: list[Scene] = []
        self.bible: dict[str, CharacterBibleEntry] = {}
        self.intents: dict[str, str] = {}

    @staticmethod
    def _build_backend(config: AutoDubConfig) -> DirectorBackend:
        model_path = str(config.get("director", "model_path", "") or "")
        if model_path:
            cand = LlamaCppDirector(model_path)
            if cand.available():
                return cand
        return DeterministicDirector()

    def prepare(self, project: DubProject) -> None:
        self.scenes = build_scenes(project, self.backend)
        self.bible = draft_character_bible(project)
        scene_of: dict[str, Scene] = {}
        for scene in self.scenes:
            for uid in scene.utterance_ids:
                scene_of[uid] = scene
        for utt in project.utterances:
            scene = scene_of.get(utt.utt_id)
            context = scene.summary if scene else ""
            tag = self.backend.tag_intent(utt.text_src, context)
            self.intents[utt.utt_id] = tag
            utt.intent_tag = tag

    def register_for(self, speaker_id: str) -> float:
        entry = self.bible.get(speaker_id)
        return float(entry.register) if entry else 0.5

    def candidates_for(self, utt: Utterance, target_lang: str, n: int = 4) -> list[str]:
        register = self.register_for(utt.speaker_id)
        glossary = self._glossary_for_scene(utt.utt_id)
        cands = generate_translation_candidates(
            utt.text_src,
            target_lang,
            glossary=glossary,
            register=register,
            backend=self.translation_backend,
        )
        if self.intents.get(utt.utt_id) in ("sarcasm", "joke"):
            # Preserve the line's emotional polarity: never turn a jab into praise.
            cands = [c for c in cands if not _looks_like_praise_inversion(utt.text_src, c)] or cands
        return cands[:n]

    def _glossary_for_scene(self, utt_id: str) -> dict[str, str]:
        raw = self.glossary or (self.config.get("director", "glossary", {}) or {})
        return {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}

    def summary(self) -> dict[str, Any]:
        return {
            "backend": self.backend.name,
            "scenes": [
                {"scene_id": s.scene_id, "summary": s.summary, "utterances": len(s.utterance_ids)}
                for s in self.scenes
            ],
            "speakers": {
                spk: {
                    "register": round(e.register, 3),
                    "catchphrases": e.catchphrases,
                    "pronoun_formality": e.pronoun_formality,
                }
                for spk, e in self.bible.items()
            },
            "intents": dict(self.intents),
        }

    def export_bible(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.summary(), ensure_ascii=False, indent=2), encoding="utf-8")
        return p


def _looks_like_praise_inversion(src: str, cand: str) -> bool:
    """Cheap polarity check: a sarcastic source should not become unambiguously positive."""
    src_neg = bool(re.search(r"\b(not|never|no|bad|stupid|awful)\b", src, re.I))
    cand_pos = bool(re.search(r"\b(great|excellent|wonderful|perfect|amazing)\b", cand, re.I))
    return src_neg and cand_pos
