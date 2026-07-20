"""Private deterministic resampling primitives."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike


def stable_seed(base_seed: int, values: Sequence[object]) -> int:
    """Derive a deterministic NumPy seed from a seed and group values."""
    payload = "|".join(str(value) for value in values).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    offset = int.from_bytes(digest[:4], byteorder="little", signed=False)
    return int((base_seed + offset) % (2**32))


def percentile_interval(
    values: ArrayLike,
    *,
    confidence_level: float,
) -> tuple[float, float]:
    """Return a two-sided empirical percentile interval for finite input."""
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between zero and one.")

    sample = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(sample)):
        raise ValueError("values must contain only finite values.")

    alpha = 0.5 * (1.0 - confidence_level)
    return (
        float(np.quantile(sample, alpha)),
        float(np.quantile(sample, 1.0 - alpha)),
    )
