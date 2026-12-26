"""Content-addressed artifact cache lifecycle (time + size based GC).

The pipeline keeps source-side analysis under
``execution.cache_dir / <media_hash>/``.  Without a reaper that directory grows
forever, which is a real failure mode on the 8 GB reference laptop.  This module
implements an explicit, conservative garbage collector:

* only direct children of the cache root are considered (no recursive guessing);
* an entry is removed when it is older than ``execution.cache_max_age_days``;
* after age eviction the remaining entries are evicted least-recently-used until
  the cache fits inside ``execution.cache_max_gb``;
* symlinks are never followed or deleted.

The CLI exposes it as ``autodub cache gc`` and the pipeline runs it once per
render (it is cheap: only directory metadata is touched until something must be
deleted).
"""

from __future__ import annotations

import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_MAX_AGE_DAYS = 14.0
DEFAULT_MAX_GB = 8.0


@dataclass
class CacheGCEntry:
    path: Path
    bytes: int
    age_days: float


@dataclass
class CacheGCResult:
    root: Path
    scanned_bytes: int = 0
    freed_bytes: int = 0
    removed: list[CacheGCEntry] = field(default_factory=list)
    kept: int = 0
    dry_run: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "root": str(self.root),
            "scanned_mb": round(self.scanned_bytes / (1024 * 1024), 2),
            "freed_mb": round(self.freed_bytes / (1024 * 1024), 2),
            "removed": [str(e.path) for e in self.removed],
            "kept": self.kept,
            "dry_run": self.dry_run,
        }


def resolve_cache_root(config: object, repo_root: Path | None = None) -> Path:
    """Resolve ``execution.cache_dir`` exactly like the pipeline does."""
    raw = ".autodub_cache"
    get = getattr(config, "get", None)
    if callable(get):
        raw = str(get("execution", "cache_dir", raw))
    root = Path(raw)
    if root.is_absolute():
        return root
    base = Path(repo_root) if repo_root is not None else Path.cwd()
    return base / "demo_output" / root


def _latest_mtime(path: Path) -> float:
    latest = path.stat().st_mtime
    for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
        for name in filenames:
            child = Path(dirpath) / name
            try:
                if child.is_symlink():
                    continue
                latest = max(latest, child.stat().st_mtime)
            except OSError:
                continue
        # Do not descend into symlinked directories.
        dirnames[:] = [d for d in dirnames if not (Path(dirpath) / d).is_symlink()]
    return latest


def _entry_size(path: Path) -> int:
    total = 0
    for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
        for name in filenames:
            child = Path(dirpath) / name
            try:
                if child.is_symlink():
                    continue
                total += child.stat().st_size
            except OSError:
                continue
        dirnames[:] = [d for d in dirnames if not (Path(dirpath) / d).is_symlink()]
    return total


def gc_artifact_cache(
    root: str | Path,
    *,
    max_bytes: int | None = None,
    max_age_days: float = DEFAULT_MAX_AGE_DAYS,
    dry_run: bool = False,
    now: float | None = None,
) -> CacheGCResult:
    """Evict expired and least-recently-used cache entries under ``root``."""
    cache_root = Path(root)
    result = CacheGCResult(root=cache_root, dry_run=dry_run)
    if not cache_root.is_dir():
        return result

    now = time.time() if now is None else float(now)
    entries: list[CacheGCEntry] = []
    for child in cache_root.iterdir():
        if child.is_symlink() or not child.is_dir():
            continue
        try:
            size = _entry_size(child)
            mtime = _latest_mtime(child)
        except OSError:
            continue
        age_days = max(0.0, (now - mtime) / 86400.0)
        entries.append(CacheGCEntry(child, size, age_days))
        result.scanned_bytes += size

    keep: list[CacheGCEntry] = []
    for entry in entries:
        if max_age_days > 0 and entry.age_days > max_age_days:
            result.removed.append(entry)
            result.freed_bytes += entry.bytes
            if not dry_run:
                shutil.rmtree(entry.path, ignore_errors=True)
        else:
            keep.append(entry)

    if max_bytes is not None and max_bytes >= 0:
        keep.sort(key=lambda e: e.age_days, reverse=True)  # oldest first
        total = sum(e.bytes for e in keep)
        while total > max_bytes and keep:
            entry = keep.pop(0)
            result.removed.append(entry)
            result.freed_bytes += entry.bytes
            total -= entry.bytes
            if not dry_run:
                shutil.rmtree(entry.path, ignore_errors=True)

    result.kept = len(keep)
    return result


def gc_from_config(config: object, *, repo_root: Path | None = None, dry_run: bool = False) -> CacheGCResult:
    """Read the GC budget from configuration and collect the cache."""
    max_gb = float(config.get("execution", "cache_max_gb", DEFAULT_MAX_GB))  # type: ignore[attr-defined]
    max_age = float(config.get("execution", "cache_max_age_days", DEFAULT_MAX_AGE_DAYS))  # type: ignore[attr-defined]
    return gc_artifact_cache(
        resolve_cache_root(config, repo_root=repo_root),
        max_bytes=max(0, int(max_gb * 1024**3)),
        max_age_days=max_age,
        dry_run=dry_run,
    )
