"""Tests for shell-adjusted breakpoint bootstrapping."""

from __future__ import annotations

import numpy as np
import pandas as pd

from phaseops.analysis.formal_ladder_adjusted_breakpoint_bootstrap import (
    bootstrap_selected_adjusted_breakpoints,
)

SHELLS = (
    "a0",
    "a1",
    "a2",
    "a3",
    "a4",
)


def _trajectory_fixture() -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    breakpoint = np.log1p(2.5)

    for shell_index, shell in enumerate(SHELLS):
        for trajectory_index in range(40):
            distance = 0.1 + 0.65 * shell_index + trajectory_index / 25.0

            transformed_distance = np.log1p(distance)

            transformed_error = (
                -3.0
                + 0.25 * shell_index
                + 1.2 * transformed_distance
                - 0.8
                * np.maximum(
                    0.0,
                    transformed_distance - breakpoint,
                )
            )

            rows.append(
                {
                    "support_level": "s0",
                    "shell": shell,
                    "trajectory_index": (trajectory_index),
                    "support_distance_knn_mean": (distance),
                    "model_relative_l2_final_seed_mean": (10.0**transformed_error),
                }
            )

    return pd.DataFrame(rows)


def _comparison_fixture(
    *,
    curve_shape: str,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "support_level": "s0",
                "target": "final_error",
                "target_column": ("model_relative_l2_final_seed_mean"),
                "primary_curve_shape": (curve_shape),
                "continuous_breakpoint_distance": 2.5,
                "continuous_slope_before": 1.2,
                "continuous_slope_after": 0.4,
                "continuous_slope_change": -0.8,
                "cv_improvement_continuous_vs_linear": 0.1,
                "delta_bic_continuous_vs_linear": 20.0,
                "continuous_n_left": 100,
                "continuous_n_right": 100,
            }
        ]
    )


def test_adjusted_breakpoint_bootstrap_is_reproducible() -> None:
    kwargs = {
        "n_bootstrap": 50,
        "seed": 123,
        "min_segment_size": 20,
        "max_breakpoint_candidates": 64,
    }

    first_samples, first_summary = bootstrap_selected_adjusted_breakpoints(
        _trajectory_fixture(),
        _comparison_fixture(curve_shape=("continuous_segmented")),
        **kwargs,
    )

    second_samples, second_summary = bootstrap_selected_adjusted_breakpoints(
        _trajectory_fixture(),
        _comparison_fixture(curve_shape=("continuous_segmented")),
        **kwargs,
    )

    pd.testing.assert_frame_equal(
        first_samples,
        second_samples,
    )

    pd.testing.assert_frame_equal(
        first_summary,
        second_summary,
    )

    assert (
        first_summary.loc[
            0,
            "bootstrap_valid_fraction",
        ]
        == 1.0
    )

    assert (
        first_summary.loc[
            0,
            "flattening_fraction",
        ]
        == 1.0
    )

    assert (
        first_summary.loc[
            0,
            "breakpoint_distance_ci_low",
        ]
        < 2.5
        < first_summary.loc[
            0,
            "breakpoint_distance_ci_high",
        ]
    )


def test_bootstrap_skips_linear_combinations() -> None:
    samples, summary = bootstrap_selected_adjusted_breakpoints(
        _trajectory_fixture(),
        _comparison_fixture(curve_shape="linear"),
        n_bootstrap=10,
        min_segment_size=20,
        max_breakpoint_candidates=32,
    )

    assert samples.empty
    assert summary.empty
