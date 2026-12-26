from __future__ import annotations

import time
from pathlib import Path

from autodub.core.cache import gc_artifact_cache, resolve_cache_root


def test_resolve_cache_root_matches_pipeline_layout(tmp_path: Path) -> None:
    class _Config:
        def __init__(self, cache_dir: str) -> None:
            self.cache_dir = cache_dir

        def get(self, section: str, key: str, default: object = None) -> object:
            assert section == "execution"
            return self.cache_dir if key == "cache_dir" else default

    assert (
        resolve_cache_root(_Config(".autodub_cache"), repo_root=tmp_path)
        == tmp_path / "demo_output" / ".autodub_cache"
    )
    absolute = tmp_path / "absolute_cache"
    assert resolve_cache_root(_Config(str(absolute)), repo_root=tmp_path) == absolute


def _entry(root: Path, name: str, bytes_: int, age_days: float, now: float) -> Path:
    path = root / name
    path.mkdir()
    payload = path / "payload.bin"
    payload.write_bytes(b"x" * bytes_)
    stamp = now - age_days * 86400.0
    import os

    os.utime(payload, (stamp, stamp))
    os.utime(path, (stamp, stamp))
    return path


def test_gc_removes_expired_entries(tmp_path: Path) -> None:
    now = time.time()
    fresh = _entry(tmp_path, "fresh", 10, 1.0, now)
    stale = _entry(tmp_path, "stale", 10, 30.0, now)

    result = gc_artifact_cache(tmp_path, max_age_days=14.0, now=now)

    assert result.removed[0].path == stale
    assert not stale.exists()
    assert fresh.exists()
    assert result.freed_bytes == 10
    assert result.kept == 1


def test_gc_evicts_least_recently_used_to_fit_budget(tmp_path: Path) -> None:
    now = time.time()
    old = _entry(tmp_path, "old", 600, 5.0, now)
    mid = _entry(tmp_path, "mid", 600, 2.0, now)
    new = _entry(tmp_path, "new", 600, 0.1, now)

    result = gc_artifact_cache(tmp_path, max_bytes=600, max_age_days=0, now=now)

    assert not old.exists()
    assert not mid.exists()
    assert new.exists()
    assert result.freed_bytes == 1200
    assert result.kept == 1


def test_gc_dry_run_reports_without_deleting(tmp_path: Path) -> None:
    now = time.time()
    stale = _entry(tmp_path, "stale", 42, 30.0, now)

    result = gc_artifact_cache(tmp_path, max_age_days=1.0, now=now, dry_run=True)

    assert stale.exists()
    assert result.removed and result.removed[0].bytes == 42
    assert result.dry_run is True


def test_gc_never_follows_or_deletes_symlinks(tmp_path: Path) -> None:
    import os
    import shutil

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "precious.bin").write_bytes(b"do not delete" * 10)

    cache = tmp_path / "cache"
    cache.mkdir()
    link = cache / "linked"
    try:
        os.symlink(outside, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        shutil.rmtree(outside, ignore_errors=True)
        import pytest

        pytest.skip("symlink creation is not permitted on this platform")

    try:
        result = gc_artifact_cache(cache, max_bytes=0, max_age_days=1.0, now=time.time())

        assert result.removed == []
        assert result.freed_bytes == 0
        assert link.is_symlink()
        assert (outside / "precious.bin").read_bytes() == b"do not delete" * 10
    finally:
        shutil.rmtree(outside, ignore_errors=True)
        if link.is_symlink():
            link.unlink()
