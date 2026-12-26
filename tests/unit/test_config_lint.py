"""Design Law #4: every config key is consumed or deleted; NC weights block commercial."""

from __future__ import annotations

from pathlib import Path

import pytest

from autodub.core.config import AutoDubConfig
from autodub.core.config_audit import dead_config_keys, scan_package
from autodub.core.errors import ConfigError
from autodub.core.pipeline import PipelineExecutor
from autodub.models.registry import validate_license_profile

REPO_ROOT = Path(__file__).resolve().parents[2]


PROFILES = ["default"] + sorted(p.stem for p in (REPO_ROOT / "configs" / "profiles").glob("*.yaml"))


@pytest.mark.parametrize("profile", PROFILES)
def test_no_dead_config_keys(profile: str) -> None:
    cfg = AutoDubConfig.load(profile=profile)
    usage = scan_package(REPO_ROOT / "python" / "autodub")
    assert dead_config_keys(cfg.data, usage) == []


def test_runtime_consumption_tracking() -> None:
    cfg = AutoDubConfig.load(profile="fast")
    assert cfg.unconsumed_keys()
    cfg.get("vad", "threshold")
    assert "vad.threshold" not in cfg.unconsumed_keys()
    cfg.get("quality_bars")
    assert not any(k.startswith("quality_bars") for k in cfg.unconsumed_keys())


def test_commercial_profile_blocks_noncommercial_weights() -> None:
    blocked = validate_license_profile(["nllb-200-distilled-600M", "pocket-tts"], "commercial")
    assert blocked == ["nllb-200-distilled-600M"]
    assert validate_license_profile(["pocket-tts", "kokoro-82m"], "commercial") == []
    # Personal/research is allowed to use NC weights.
    assert validate_license_profile(["nllb-200-distilled-600M"], "personal-research") == []


def test_pipeline_rejects_nc_weights_in_commercial_profile() -> None:
    cfg = AutoDubConfig.load(
        profile="fast",
        overrides={"project": {"license_profile": "commercial"}, "tts": {"default_engine": "nllb-200-distilled-600M"}},
    )
    with pytest.raises(ConfigError):
        PipelineExecutor(config=cfg)


def test_pipeline_rejects_unknown_license_profile() -> None:
    cfg = AutoDubConfig.load(overrides={"project": {"license_profile": "whatever"}})
    with pytest.raises(ConfigError):
        PipelineExecutor(config=cfg)
