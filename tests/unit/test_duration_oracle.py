"""Unit tests for the DurationOracle (online ridge duration prediction)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autodub.voices.duration_oracle import (
    MIN_OBSERVATIONS,
    DurationOracle,
    extract_features,
    get_oracle,
)


def test_cold_start_uses_language_prior() -> None:
    oracle = DurationOracle()
    pred = oracle.predict("carrier", "en", "this is a short sentence", rate=1.0)
    assert 0.2 <= pred <= 10.0
    assert oracle.observation_count("carrier", "en") == 0


def test_online_learning_tracks_measured_duration() -> None:
    oracle = DurationOracle()
    text = "the quick brown fox jumps over the lazy dog"
    true_sec = 2.4
    for _ in range(30):
        oracle.observe("carrier", "en", text, measured_sec=true_sec, rate=1.0)
    assert oracle.observation_count("carrier", "en") == 30
    pred = oracle.predict("carrier", "en", text, rate=1.0)
    assert abs(pred - true_sec) / true_sec < 0.15


def test_rate_scales_prediction() -> None:
    oracle = DurationOracle()
    slow = oracle.predict("carrier", "en", "hello world", rate=0.8)
    fast = oracle.predict("carrier", "en", "hello world", rate=1.2)
    assert slow > fast


def test_persistence_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "oracle.json"
    oracle = DurationOracle(path)
    for _ in range(MIN_OBSERVATIONS + 2):
        oracle.observe("carrier", "hi", "नमस्ते दुनिया", measured_sec=1.1)
    assert path.exists()
    reloaded = DurationOracle(path)
    assert reloaded.observation_count("carrier", "hi") == MIN_OBSERVATIONS + 2
    assert reloaded.predict("carrier", "hi", "नमस्ते दुनिया") == oracle.predict(
        "carrier", "hi", "नमस्ते दुनिया"
    )


def test_features_are_finite_and_fixed_dim() -> None:
    x = extract_features("hello, world!", "en", rate=1.1, register=0.8)
    assert x.shape == (10,)
    assert np.isfinite(x).all()


def test_get_oracle_is_cached_per_dir(tmp_path: Path) -> None:
    assert get_oracle(tmp_path) is get_oracle(tmp_path)
