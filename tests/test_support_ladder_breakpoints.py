"""Tests for support-ladder breakpoint comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd

from phaseops.analysis.support_ladder.breakpoints import (
    summarize_support_ladder_breakpoints,
)


def _segmented_fixture() -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    shells = (
        "a0",
        "a1",
        "a2",
        "a3",
        "a4",
    )

    for support_index, support in enumerate(
        (
            "s0",
            "s1",
        )
    ):
        for shell_index, shell in enumerate(shells):
            for trajectory_index in range(20):
                distance = 0.1 + shell_index + trajectory_index / 20.0

                transformed_distance = np.log1p(distance)

                breakpoint = np.log1p(2.5)

                transformed_error = (
                    -3.0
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


def test_formal_breakpoint_summary_recovers_segmented_shape() -> None:
    result = summarize_support_ladder_breakpoints(
        _segmented_fixture(),
        target_columns={"final_error": ("model_relative_l2_final_seed_mean")},
        support_levels=(
            "s0",
            "s1",
        ),
        n_splits=5,
        seed=123,
        min_segment_size=10,
    )

    assert len(result) == 2

    assert result["fit_available"].all()

    assert (result["cv_rmse_log10_continuous"] < result["cv_rmse_log10_linear"]).all()

    assert (result["primary_curve_shape"] == "continuous_segmented").all()

    assert np.allclose(
        result["continuous_breakpoint_distance"],
        2.5,
        atol=0.25,
    )
