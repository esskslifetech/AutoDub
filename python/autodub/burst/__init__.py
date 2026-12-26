"""Free-GPU burst tier: consent-gated, signed manifests, verified returns."""

from autodub.burst.worker import (
    BURST_USE,
    BurstJob,
    BurstSegment,
    consent_allows_burst,
    make_bundle,
    run_burst_job,
    unpack_bundle,
    verify_burst_results,
)

__all__ = [
    "BURST_USE",
    "BurstJob",
    "BurstSegment",
    "consent_allows_burst",
    "make_bundle",
    "run_burst_job",
    "unpack_bundle",
    "verify_burst_results",
]
