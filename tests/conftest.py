"""Shared test setup: secrets, isolated passport store, native-extension policy.

The native C++ core is optional for pure-Python tests. When it is not built for
the running interpreter we install an empty stub module so imports keep working,
and tests that exercise DSP are skipped (they run in CI where the extension is
built).
"""

from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = REPO_ROOT / "python" / "autodub"

# Test-only signing secret. Production requires AUTODUB_PASSPORT_SECRET explicitly.
os.environ.setdefault("AUTODUB_PASSPORT_SECRET", "autodub-test-secret")
_TEST_STORE_DIR = Path(tempfile.mkdtemp(prefix="autodub-tests-"))
os.environ.setdefault("AUTODUB_PASSPORT_STORE", str(_TEST_STORE_DIR / "voice_passports.json"))
atexit.register(shutil.rmtree, _TEST_STORE_DIR, True)


def _native_built() -> bool:
    from importlib.machinery import EXTENSION_SUFFIXES

    return any(
        path
        for suffix in EXTENSION_SUFFIXES
        for path in PKG_DIR.glob(f"_autodub_cpp*{suffix}")
    )


HAS_NATIVE = _native_built()
if not HAS_NATIVE and "autodub._autodub_cpp" not in sys.modules:
    sys.modules["autodub._autodub_cpp"] = types.ModuleType("autodub._autodub_cpp")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if HAS_NATIVE:
        return
    skip = pytest.mark.skip(reason="native C++ extension not built for this interpreter")
    for item in items:
        module = getattr(item, "module", None)
        if module is not None and getattr(module, "REQUIRES_NATIVE_CPP", False):
            item.add_marker(skip)


@pytest.fixture()
def consented_registry(tmp_path: Path):
    """Explicit test consent: an enrolled voice in an isolated registry.

    Production ships no seeded passports; tests create their own consented voice.
    """
    import time

    import numpy as np

    from autodub.core.contracts import Speaker, VoicePassport, pack_embedding
    from autodub.voices.registry import VoiceRegistry

    registry = VoiceRegistry(tmp_path / "passports.json")
    now = int(time.time())
    passport = VoicePassport(
        passport_id="vp_test_auto",
        subject_id="auto",
        consent_artifact_uri="consent://signed/test_auto.pdf",
        consent_unix=now - 60,
        expires_unix=now + 86400,
        allowed_langs=["*"],
        allowed_uses=["dubbing"],
        synthetic_disclosure=True,
    )
    registry.register(
        Speaker(
            speaker_id="spk_auto",
            display_name="Test Auto",
            avg_pitch_hz=165.0,
            speaking_rate=4.8,
            embedding=pack_embedding(np.ones(256, dtype=np.float32)),
            passport=passport,
        )
    )
    return registry


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    return Path(__file__).resolve().parent / "fixtures"
