"""Metrics for batches of one-step field predictions."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

Array: TypeAlias = NDArray[np.float64]


def relative_l2_per_sample(
    prediction: NDArray[np.floating],
    target: NDArray[np.floating],
    *,
    eps: float = 1e-12,
) -> Array:
    """Return one relative L2 error per ``(n_samples, n_grid)`` row."""
    pred = np.asarray(prediction, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)

    if pred.shape != tgt.shape:
        raise ValueError(
            f"prediction and target shapes differ: {pred.shape} vs {tgt.shape}."
        )
    if pred.ndim != 2:
        raise ValueError("prediction and target must have shape (n_samples, n_grid).")

    diff_norm = np.linalg.norm(pred - tgt, axis=1)
    target_norm = np.linalg.norm(tgt, axis=1)
    return diff_norm / np.maximum(target_norm, eps)


def global_relative_l2(
    prediction: NDArray[np.floating],
    target: NDArray[np.floating],
    *,
    eps: float = 1e-12,
) -> float:
    """Return one relative L2 error over all elements of equally shaped arrays."""
    pred = np.asarray(prediction, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)

    if pred.shape != tgt.shape:
        raise ValueError(
            f"prediction and target shapes differ: {pred.shape} vs {tgt.shape}."
        )

    numerator = float(np.linalg.norm(pred - tgt))
    denominator = max(float(np.linalg.norm(tgt)), eps)
    return numerator / denominator


def mse(
    prediction: NDArray[np.floating],
    target: NDArray[np.floating],
) -> float:
    """Return mean squared error over all elements of equally shaped arrays."""
    pred = np.asarray(prediction, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)

    if pred.shape != tgt.shape:
        raise ValueError(
            f"prediction and target shapes differ: {pred.shape} vs {tgt.shape}."
        )

    return float(np.mean((pred - tgt) ** 2))
