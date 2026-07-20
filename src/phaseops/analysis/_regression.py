"""Private ordinary least-squares and information-criterion primitives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LeastSquaresFit:
    """An unconstrained ordinary least-squares fit."""

    coefficients: np.ndarray
    fitted: np.ndarray
    residuals: np.ndarray
    sse: float


def least_squares_fit(
    design: np.ndarray,
    response: np.ndarray,
) -> LeastSquaresFit:
    """Fit a float64 response to a two-dimensional design matrix."""
    design_array = np.asarray(design, dtype=np.float64)
    response_array = np.asarray(response, dtype=np.float64)

    if design_array.ndim != 2:
        raise ValueError("design must be two-dimensional.")
    if response_array.ndim != 1:
        raise ValueError("response must be one-dimensional.")
    if design_array.shape[0] != response_array.shape[0]:
        raise ValueError("design and response must have the same number of rows.")

    coefficients, *_ = np.linalg.lstsq(design_array, response_array, rcond=None)
    fitted = design_array @ coefficients
    residuals = response_array - fitted
    return LeastSquaresFit(
        coefficients=coefficients.astype(np.float64),
        fitted=fitted.astype(np.float64),
        residuals=residuals.astype(np.float64),
        sse=float(np.sum(residuals**2)),
    )


def bic_from_sse(
    *,
    n_observations: int,
    n_parameters: int,
    sse: float,
) -> float:
    """Compute BIC using the repository's tiny-positive SSE guard."""
    safe_sse = max(float(sse), np.finfo(np.float64).tiny)
    return float(
        n_observations * np.log(safe_sse / n_observations)
        + n_parameters * np.log(n_observations)
    )
