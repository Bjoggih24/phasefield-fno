"""Characterization tests for shared regression primitives."""

from __future__ import annotations

import numpy as np
import pytest

from phaseops.analysis._regression import bic_from_sse, least_squares_fit


def test_least_squares_coefficients_and_sse_are_preserved() -> None:
    design = np.asarray(
        [
            [1.0, 0.0],
            [1.0, 1.0],
            [1.0, 2.0],
        ],
        dtype=np.float64,
    )
    response = np.asarray([1.0, 3.0, 4.0], dtype=np.float64)

    fit = least_squares_fit(design, response)

    np.testing.assert_allclose(fit.coefficients, [7.0 / 6.0, 1.5])
    np.testing.assert_allclose(fit.fitted, [7.0 / 6.0, 8.0 / 3.0, 25.0 / 6.0])
    np.testing.assert_allclose(fit.residuals, [-1.0 / 6.0, 1.0 / 3.0, -1.0 / 6.0])
    assert fit.sse == pytest.approx(1.0 / 6.0)


def test_bic_preserves_formula_and_tiny_sse_guard() -> None:
    assert bic_from_sse(n_observations=3, n_parameters=2, sse=0.5) == pytest.approx(
        -3.1780538303479458
    )
    assert bic_from_sse(n_observations=3, n_parameters=2, sse=0.0) == pytest.approx(
        -2126.2878678854604
    )


@pytest.mark.parametrize(
    ("design", "response", "message"),
    [
        (np.ones(3), np.ones(3), "design must be two-dimensional"),
        (np.ones((3, 1)), np.ones((3, 1)), "response must be one-dimensional"),
        (np.ones((2, 1)), np.ones(3), "same number of rows"),
    ],
)
def test_least_squares_validates_shapes(
    design: np.ndarray,
    response: np.ndarray,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        least_squares_fit(design, response)
