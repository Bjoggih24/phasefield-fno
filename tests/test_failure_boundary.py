"""Tests for failure-boundary reliability models."""

from __future__ import annotations

import numpy as np

from phaseops.analysis.failure_boundary import (
    bootstrap_models,
    compare_boundary_models,
    fit_continuous_segmented,
    fit_discontinuous_threshold,
    fit_linear,
)


def test_continuous_segmented_fit_recovers_known_breakpoint() -> None:
    distance = np.linspace(
        0.0,
        20.0,
        200,
    )

    transformed = np.log1p(distance)

    true_breakpoint = 5.0
    breakpoint_log = np.log1p(true_breakpoint)

    log_error = (
        -3.0
        + 0.2 * transformed
        + 1.5
        * np.maximum(
            0.0,
            transformed - breakpoint_log,
        )
    )

    error = 10.0**log_error

    fit = fit_continuous_segmented(
        distance,
        error,
        min_segment_size=20,
    )

    assert np.isclose(
        fit["breakpoint_distance"],
        true_breakpoint,
        atol=0.2,
    )

    assert np.isclose(
        fit["slope_before"],
        0.2,
        atol=0.03,
    )

    assert np.isclose(
        fit["slope_after"],
        1.7,
        atol=0.03,
    )


def test_threshold_fit_recovers_known_jump() -> None:
    distance = np.linspace(
        0.0,
        20.0,
        200,
    )

    transformed = np.log1p(distance)

    true_breakpoint = 4.0

    log_error = np.where(
        distance <= true_breakpoint,
        -3.0 + 0.2 * transformed,
        -2.0 + 0.2 * transformed,
    )

    error = 10.0**log_error

    fit = fit_discontinuous_threshold(
        distance,
        error,
        min_segment_size=20,
    )

    assert np.isclose(
        fit["breakpoint_distance"],
        true_breakpoint,
        atol=0.2,
    )

    assert np.isclose(
        fit["jump_log10_error"],
        1.0,
        atol=0.05,
    )


def test_cross_validation_detects_continuous_cliff() -> None:
    distance = np.linspace(
        0.0,
        20.0,
        200,
    )

    transformed = np.log1p(distance)

    breakpoint_log = np.log1p(5.0)

    error = 10.0 ** (
        -3.0
        + 0.2 * transformed
        + 1.5
        * np.maximum(
            0.0,
            transformed - breakpoint_log,
        )
    )

    summary = compare_boundary_models(
        distance,
        error,
        n_splits=5,
        seed=123,
        min_segment_size=20,
    )

    assert summary["n_splits"] == 5

    # The continuous segmented model should substantially outperform
    # a single linear reliability curve.
    assert summary["cv_improvement_continuous_vs_linear"] > 0.2

    assert summary["cv_rmse_log10_continuous"] < summary["cv_rmse_log10_linear"]

    # The synthetic relationship is exactly segmented and should be
    # recovered to high numerical accuracy.
    assert summary["cv_rmse_log10_continuous"] < 0.01

    # The more flexible discontinuous model should also detect the
    # nonlinear boundary, but it is not required to be worse than the
    # continuous model under cross-validation.
    assert summary["cv_improvement_threshold_vs_linear"] > 0.2


def test_linear_data_prefers_linear_bic() -> None:
    rng = np.random.default_rng(123)

    distance = np.linspace(
        0.0,
        10.0,
        100,
    )

    transformed = np.log1p(distance)

    error = 10.0 ** (
        -3.0
        + 0.7 * transformed
        + rng.normal(
            0.0,
            0.02,
            size=distance.size,
        )
    )

    linear = fit_linear(
        distance,
        error,
    )

    continuous = fit_continuous_segmented(
        distance,
        error,
        min_segment_size=10,
    )

    threshold = fit_discontinuous_threshold(
        distance,
        error,
        min_segment_size=10,
    )

    assert linear["bic"] < continuous["bic"]

    assert linear["bic"] < threshold["bic"]


def test_boundary_bootstrap_is_reproducible() -> None:
    distance = np.linspace(
        0.0,
        20.0,
        100,
    )

    transformed = np.log1p(distance)

    breakpoint_log = np.log1p(5.0)

    error = 10.0 ** (
        -3.0
        + 0.2 * transformed
        + 1.2
        * np.maximum(
            0.0,
            transformed - breakpoint_log,
        )
    )

    first = bootstrap_models(
        distance,
        error,
        n_bootstrap=50,
        seed=321,
        min_segment_size=10,
    )

    second = bootstrap_models(
        distance,
        error,
        n_bootstrap=50,
        seed=321,
        min_segment_size=10,
    )

    assert first == second

    assert first["continuous_n_bootstrap_valid"] == 50

    assert first["continuous_breakpoint_distance_ci_low"] < 5.0

    assert first["continuous_breakpoint_distance_ci_high"] > 5.0
