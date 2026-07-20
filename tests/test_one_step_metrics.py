"""Characterization tests for one-step evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from phaseops.metrics.one_step import (
    global_relative_l2,
    mse,
    relative_l2_per_sample,
)


def test_one_step_metrics_preserve_values_shapes_and_float64() -> None:
    prediction = np.asarray([[1, 2], [3, 5]], dtype=np.float32)
    target = np.asarray([[1, 1], [3, 4]], dtype=np.float32)

    per_sample = relative_l2_per_sample(prediction, target)

    assert per_sample.shape == (2,)
    assert per_sample.dtype == np.float64
    np.testing.assert_allclose(per_sample, [1.0 / np.sqrt(2.0), 0.2])
    assert global_relative_l2(prediction, target) == pytest.approx(np.sqrt(2.0 / 27.0))
    assert mse(prediction, target) == pytest.approx(0.5)


def test_zero_targets_use_denominator_protection() -> None:
    prediction = np.asarray([[3.0, 4.0]])
    target = np.zeros((1, 2), dtype=np.float64)

    np.testing.assert_array_equal(
        relative_l2_per_sample(prediction, target, eps=2.0),
        [2.5],
    )
    assert global_relative_l2(prediction, target, eps=2.0) == 2.5


def test_one_step_metrics_reject_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="prediction and target shapes differ"):
        mse(np.zeros((2, 3)), np.zeros((2, 2)))

    with pytest.raises(ValueError, match="must have shape"):
        relative_l2_per_sample(np.zeros(3), np.zeros(3))
