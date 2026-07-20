"""Characterization tests for deterministic analysis resampling helpers."""

from __future__ import annotations

import numpy as np
import pytest

from phaseops.analysis._resampling import percentile_interval, stable_seed


@pytest.mark.parametrize(
    ("base_seed", "values", "expected"),
    [
        (0, (), 1120186595),
        (123, ("s0", "final_error"), 3619214662),
        (20260719, ("a4",), 3055116468),
        (2**32 - 1, (1, None, 3.5), 4214280895),
    ],
)
def test_stable_seed_has_fixed_expected_values(
    base_seed: int,
    values: tuple[object, ...],
    expected: int,
) -> None:
    assert stable_seed(base_seed, values) == expected


@pytest.mark.parametrize(
    ("confidence_level", "expected"),
    [
        (0.5, (1.0, 3.0)),
        (0.8, (0.3999999999999999, 3.6)),
        (0.95, (0.10000000000000009, 3.9)),
    ],
)
def test_percentile_interval_matches_empirical_quantiles(
    confidence_level: float,
    expected: tuple[float, float],
) -> None:
    values = np.arange(5, dtype=np.float64)

    assert (
        percentile_interval(
            values,
            confidence_level=confidence_level,
        )
        == expected
    )


@pytest.mark.parametrize("confidence_level", [0.0, 1.0, -0.1, 1.1])
def test_percentile_interval_validates_confidence_level(
    confidence_level: float,
) -> None:
    with pytest.raises(ValueError, match="strictly between"):
        percentile_interval([1.0, 2.0], confidence_level=confidence_level)


def test_percentile_interval_does_not_silently_filter_nonfinite_values() -> None:
    with pytest.raises(ValueError, match="finite"):
        percentile_interval([1.0, np.nan], confidence_level=0.95)
