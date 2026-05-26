"""Error metrics for trajectory and rollout evaluation."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

Array: TypeAlias = NDArray[np.float64]


def relative_l2_error_over_time(
    prediction: NDArray[np.floating],
    reference: NDArray[np.floating],
    *,
    eps: float = 1e-12,
) -> Array:
    """
    Compute relative L2 error at each saved time.

    Parameters
    ----------
    prediction:
        Predicted trajectory with shape ``(n_time, n_grid)``.
    reference:
        Reference trajectory with shape ``(n_time, n_grid)``.
    eps:
        Small number preventing division by zero.

    Returns
    -------
    np.ndarray
        Relative L2 error for each time index, shape ``(n_time,)``.
    """
    pred = np.asarray(prediction, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)

    if pred.shape != ref.shape:
        raise ValueError(
            "prediction and reference shapes differ: " f"{pred.shape} vs {ref.shape}."
        )
    if pred.ndim != 2:
        raise ValueError("prediction and reference must have shape (n_time, n_grid).")

    diff_norm = np.linalg.norm(pred - ref, axis=1)
    ref_norm = np.linalg.norm(ref, axis=1)

    return diff_norm / np.maximum(ref_norm, eps)


def mse_over_time(
    prediction: NDArray[np.floating],
    reference: NDArray[np.floating],
) -> Array:
    """Compute mean squared error at each saved time."""
    pred = np.asarray(prediction, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)

    if pred.shape != ref.shape:
        raise ValueError(
            "prediction and reference shapes differ: " f"{pred.shape} vs {ref.shape}."
        )
    if pred.ndim != 2:
        raise ValueError("prediction and reference must have shape (n_time, n_grid).")

    return np.mean((pred - ref) ** 2, axis=1)


def summarize_rollout_errors(
    prediction: NDArray[np.floating],
    reference: NDArray[np.floating],
) -> dict[str, float]:
    """Return scalar rollout error summary statistics."""
    rel_l2 = relative_l2_error_over_time(prediction, reference)
    mse = mse_over_time(prediction, reference)

    return {
        "relative_l2_initial": float(rel_l2[0]),
        "relative_l2_final": float(rel_l2[-1]),
        "relative_l2_mean": float(np.mean(rel_l2)),
        "relative_l2_max": float(np.max(rel_l2)),
        "mse_initial": float(mse[0]),
        "mse_final": float(mse[-1]),
        "mse_mean": float(np.mean(mse)),
        "mse_max": float(np.max(mse)),
    }
