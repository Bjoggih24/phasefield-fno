"""Tests for shell-adjusted support-ladder breakpoints."""

from __future__ import annotations

import numpy as np
import pandas as pd

from phaseops.analysis.support_ladder.adjusted_breakpoints import (
    summarize_shell_adjusted_breakpoints,
)

SHELLS = (
    "a0",
    "a1",
    "a2",
    "a3",
    "a4",
)


def _segmented_fixture() -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    breakpoint = np.log1p(2.5)

    for support_index, support in enumerate(
        (
            "s0",
            "s1",
        )
    ):
        for shell_index, shell in enumerate(SHELLS):
            for trajectory_index in range(40):
                distance = 0.1 + 0.65 * shell_index + trajectory_index / 25.0

                transformed_distance = np.log1p(distance)

                transformed_error = (
                    -3.0
                    + 0.35 * shell_index
                    + 0.2 * transformed_distance
                    + 1.2
                    * np.maximum(
                        0.0,
                        transformed_distance - breakpoint,
                    )
                    + 0.05 * support_index
                )

                rows.append(
                    {
                        "support_level": support,
                        "shell": shell,
                        "trajectory_index": (trajectory_index),
                        "support_distance_knn_mean": (distance),
                        "model_relative_l2_final_seed_mean": (10.0**transformed_error),
                    }
                )

    return pd.DataFrame(rows)


def _shell_confounded_linear_fixture() -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for shell_index, shell in enumerate(SHELLS):
        for trajectory_index in range(40):
            distance = 0.2 + 2.5 * shell_index + 0.03 * trajectory_index

            transformed_distance = np.log1p(distance)

            noise = 0.02 * np.sin(2.0 * np.pi * trajectory_index / 5.0)

            transformed_error = (
                -3.0 + 0.7 * shell_index + 0.4 * transformed_distance + noise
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


def test_shell_adjusted_model_recovers_true_breakpoint() -> None:
    result = summarize_shell_adjusted_breakpoints(
        _segmented_fixture(),
        target_columns={"final_error": ("model_relative_l2_final_seed_mean")},
        support_levels=(
            "s0",
            "s1",
        ),
        n_splits=5,
        seed=123,
        min_segment_size=20,
    )

    assert len(result) == 2

    assert (result["primary_curve_shape"] == "continuous_segmented").all()

    assert np.allclose(
        result["continuous_breakpoint_distance"],
        2.5,
        atol=0.25,
    )


def test_shell_adjustment_rejects_shell_confounded_knee() -> None:
    result = summarize_shell_adjusted_breakpoints(
        _shell_confounded_linear_fixture(),
        target_columns={"final_error": ("model_relative_l2_final_seed_mean")},
        support_levels=("s0",),
        n_splits=5,
        seed=321,
        min_segment_size=20,
    )

    assert len(result) == 1

    assert (
        result.loc[
            0,
            "primary_curve_shape",
        ]
        == "linear"
    )
