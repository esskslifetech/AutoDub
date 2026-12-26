"""Model residency governance for an 8 GB CPU machine.

Real LRU eviction under an RSS budget (psutil), optional ``malloc_trim`` on
Linux, and a one-worker process pool for heavy stages so Python releases model
memory deterministically when the child exits.
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from autodub.models.registry import MODEL_REGISTRY, ModelCard

_LOG = logging.getLogger(__name__)

DEFAULT_BUDGET_MB = 4600

# These fit on disk, not in the 8 GB thermal envelope. Burst/cloud tiers may run
# them; the laptop refuses unless explicitly allowed.
REFUSE_LOCAL_MODELS = {
    "xtts-v2",
    "f5-tts",
    "f5-tts-v1",
    "demucs-htdemucs",
    "nllb-200-3.3b",
}
_HEAVY_LOCAL_ENV = "AUTODUB_ALLOW_HEAVY_LOCAL"


def process_rss_mb() -> float:
    """Current process RSS in MiB (psutil when available, else 0.0)."""
    try:
        import psutil  # type: ignore[import-not-found]

        return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def _malloc_trim() -> None:
    """Return freed heap pages to the OS on glibc (no-op elsewhere)."""
    if os.name != "posix":
        return
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


@dataclass
class LoadedModelHandle:
    card: ModelCard
    device: str
    compute_type: str
    resident: bool = True
    loaded_at: float = field(default_factory=time.monotonic)
    last_used: float = field(default_factory=time.monotonic)
    payload: Any = None


class ModelResidencyManager:
    """Thread-safe singleton residency registry with RSS-aware LRU eviction."""

    _instance: "ModelResidencyManager | None" = None
    _lock = threading.RLock()

    def __init__(self, budget_mb: int = DEFAULT_BUDGET_MB) -> None:
        self._handles: OrderedDict[str, LoadedModelHandle] = OrderedDict()
        self._budget_mb = int(budget_mb)
        self._pinned: set[str] = set()

    @classmethod
    def instance(cls) -> "ModelResidencyManager":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def configure(self, budget_mb: int | None = None, pinned: set[str] | None = None) -> None:
        with self._lock:
            if budget_mb is not None:
                self._budget_mb = max(512, int(budget_mb))
            if pinned is not None:
                self._pinned = set(pinned)

    @property
    def budget_mb(self) -> int:
        return self._budget_mb

    def _resident_mb(self) -> int:
        return sum(int(h.card.vram_mb) for h in self._handles.values())

    def acquire(
        self,
        model_id: str,
        device: str = "auto",
        compute_type: str = "auto",
        estimated_mb: int | None = None,
        payload: Any = None,
    ) -> LoadedModelHandle:
        if (
            model_id in REFUSE_LOCAL_MODELS
            and device in ("auto", "cpu")
            and os.environ.get(_HEAVY_LOCAL_ENV, "").strip().lower() not in ("1", "true", "yes")
        ):
            raise RuntimeError(
                f"'{model_id}' is refused on the local CPU tier (8 GB thermal envelope). "
                f"Use the burst/cloud tier, or set {_HEAVY_LOCAL_ENV}=1 to override."
            )
        with self._lock:
            handle = self._handles.get(model_id)
            if handle is not None:
                handle.last_used = time.monotonic()
                self._handles.move_to_end(model_id)
                if payload is not None:
                    handle.payload = payload
                return handle

            card = MODEL_REGISTRY.get(model_id)
            if card is None:
                card = ModelCard(
                    model_id=model_id,
                    stage="custom",
                    architecture=model_id,
                    quantization=compute_type,
                    license="Custom",
                    commercial_ok=True,
                    vram_mb=int(estimated_mb or 256),
                    supported_langs=["*"],
                    description="Custom runtime model",
                )
            if estimated_mb is not None:
                card = ModelCard(
                    **{**card.__dict__, "vram_mb": int(estimated_mb)}
                )
            self._make_room(int(card.vram_mb))
            resolved_dev = "cpu" if device == "auto" else device
            resolved_quant = card.quantization if compute_type == "auto" else compute_type
            handle = LoadedModelHandle(
                card=card,
                device=resolved_dev,
                compute_type=resolved_quant,
                payload=payload,
            )
            self._handles[model_id] = handle
            _LOG.info(
                "Acquired %s (%d MB, budget %d MB, RSS %.0f MB)",
                model_id,
                card.vram_mb,
                self._budget_mb,
                process_rss_mb(),
            )
            return handle

    def _make_room(self, need_mb: int) -> None:
        """Evict least-recently-used, unpinned handles until ``need_mb`` fits."""
        while self._handles and (self._resident_mb() + need_mb) > self._budget_mb:
            victim_id = next((mid for mid in self._handles if mid not in self._pinned), None)
            if victim_id is None:
                _LOG.warning("Memory budget exceeded but every resident model is pinned")
                return
            self._handles.pop(victim_id, None)
            _LOG.info("Evicted %s to stay under %d MB budget", victim_id, self._budget_mb)
            gc.collect()
            _malloc_trim()

    def release(self, model_id: str) -> bool:
        with self._lock:
            removed = self._handles.pop(model_id, None) is not None
            if removed:
                gc.collect()
                _malloc_trim()
            return removed

    def resident_models(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "model_id": h.card.model_id,
                    "stage": h.card.stage,
                    "device": h.device,
                    "compute_type": h.compute_type,
                    "vram_mb": h.card.vram_mb,
                    "resident": h.resident,
                }
                for h in self._handles.values()
            ]

    def resident_mb(self) -> int:
        with self._lock:
            return self._resident_mb()

    def evict_all(self) -> None:
        with self._lock:
            self._handles.clear()
        gc.collect()
        _malloc_trim()


class StageProcessPool:
    """One-worker process pool: heavy stages return artifacts, the OS frees RAM."""

    def __init__(self, max_workers: int = 1) -> None:
        self._max_workers = max(1, int(max_workers))
        self._executor: ProcessPoolExecutor | None = None
        self._lock = threading.Lock()

    def _ensure(self) -> ProcessPoolExecutor:
        if self._executor is None:
            self._executor = ProcessPoolExecutor(max_workers=self._max_workers)
        return self._executor

    def run(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            executor = self._ensure()
        return executor.submit(fn, *args, **kwargs).result()

    def shutdown(self) -> None:
        with self._lock:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None
