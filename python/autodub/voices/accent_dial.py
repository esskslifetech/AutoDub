"""AccentDial: explicit interpolation between a speaker and a carrier embedding.

Accent is a *timbre* direction: the carrier already speaks the target language
with the desired accent, while the cloned reference supplies the person's
identity.  At ``weight=0`` the target is the pure speaker embedding; at
``weight=1`` it is the carrier embedding.  The result is L2-normalised and keeps
the speaker vector's norm so the converter sees an in-distribution input.

The identity gate always reports ``cos(SE(dub), SE(ref_speaker))`` against the
**uninterpolated** speaker reference.  Interpolation changes what we ask the
converter to render, never what we report.
"""

from __future__ import annotations

import numpy as np


def interpolate_embeddings(
    speaker: np.ndarray,
    accent: np.ndarray,
    weight: float,
) -> np.ndarray:
    """Return ``normalize((1-w) * speaker + w * accent)`` with speaker norm."""
    a = np.asarray(speaker, dtype=np.float32).reshape(-1)
    b = np.asarray(accent, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a
    if b.size != a.size:
        return a.copy()
    w = float(np.clip(weight, 0.0, 1.0))
    if w <= 0.0:
        return a.copy()
    a_norm = float(np.linalg.norm(a))
    a_unit = a / max(1e-8, a_norm)
    b_unit = b / max(1e-8, float(np.linalg.norm(b)))
    mixed = (1.0 - w) * a_unit + w * b_unit
    mixed_norm = float(np.linalg.norm(mixed))
    if mixed_norm < 1e-8:
        return a.copy()
    return (mixed / mixed_norm * max(a_norm, 1e-8)).astype(np.float32)
