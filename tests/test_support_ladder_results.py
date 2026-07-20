"""Tests for support-ladder rollout aggregation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from phaseops.analysis.support_ladder.results import (
    adjacent_support_comparisons,
    aggregate_rollouts_by_trajectory,
    join_rollouts_with_distances,
    summarize_by_support_shell,
)


def _rollout_fixture() -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for support_index, support in enumerate(("s0", "s1")):
        for shell_index, shell in enumerate(("a0", "a1")):
            for model_seed in (
                5101,
                5102,
                5103,
            ):
                for trajectory_index in range(3):
                    base_error = 0.1 + support_index + shell_index + trajectory_index

                    rows.append(
                        {
                            "support_level": support,
                            "model_seed": model_seed,
                            "shell": shell,
                            "trajectory_index": trajectory_index,
                            "prediction_mode": "residual",
                            "mass_projection": False,
                            "ic_kind": "random_fourier",
                            "epsilon": 0.05,
                            "mobility": 1.0,
                            "model_relative_l2_final": (
                                base_error + 1.0e-3 * (model_seed - 5101)
                            ),
                            "model_relative_l2_mean": (0.5 * base_error),
                            "model_relative_l2_max": (1.5 * base_error),
                            "model_mse_final": (base_error**2),
                            "persistence_relative_l2_final": 10.0,
                            "persistence_relative_l2_mean": 5.0,
                            "persistence_relative_l2_max": 10.0,
                            "prediction_energy_final": (
                                0.25 + 1.0e-4 * (model_seed - 5101)
                            ),
                            "prediction_max_energy_increase": 0.0,
                            "reference_energy_final": 0.25,
                            "reference_max_energy_increase": 0.0,
                            "prediction_max_abs_mass_drift": 0.01,
                            "reference_max_abs_mass_drift": 0.01,
                        }
                    )

    return pd.DataFrame(rows)


def _distance_fixture() -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for support_index, support in enumerate(("s0", "s1")):
        for shell_index, shell in enumerate(("a0", "a1")):
            for trajectory_index in range(3):
                rows.append(
                    {
                        "support_level": support,
                        "shell": shell,
                        "trajectory_index": trajectory_index,
                        "support_distance_knn_mean": (
                            1.0 + support_index + shell_index + trajectory_index
                        ),
                        "hf_ratio": 0.1,
                        "gradient_l2": 1.0,
                        "spectral_k95": 10.0,
                        "max_abs": 0.5,
                        "mean": 0.0,
                    }
                )

    return pd.DataFrame(rows)


def test_join_and_seed_aggregation() -> None:
    joined = join_rollouts_with_distances(
        _rollout_fixture(),
        _distance_fixture(),
    )

    assert len(joined) == 36

    trajectories = aggregate_rollouts_by_trajectory(joined)

    assert len(trajectories) == 12

    assert (trajectories["n_model_seeds"] == 3).all()

    expected = np.mean(
        [
            0.1,
            0.101,
            0.102,
        ]
    )

    row = trajectories.loc[
        (trajectories["support_level"] == "s0")
        & (trajectories["shell"] == "a0")
        & (trajectories["trajectory_index"] == 0)
    ].iloc[0]

    assert np.isclose(
        row["model_relative_l2_final_seed_mean"],
        expected,
    )

    assert np.isclose(
        row["support_distance_knn_mean"],
        1.0,
    )

    assert trajectories.columns.tolist().count("support_level") == 1

    assert trajectories.columns.tolist().count("shell") == 1

    assert trajectories.columns.tolist().count("trajectory_index") == 1

    assert "model_seed_seed_mean" not in trajectories.columns
    assert "model_seed_seed_std" not in trajectories.columns


def test_support_shell_summary_has_expected_rows() -> None:
    joined = join_rollouts_with_distances(
        _rollout_fixture(),
        _distance_fixture(),
    )

    trajectories = aggregate_rollouts_by_trajectory(joined)

    summary = summarize_by_support_shell(trajectories)

    assert len(summary) == 4

    assert (summary["n_trajectories"] == 3).all()

    assert (summary["fraction_beats_persistence_final"] == 1.0).all()


def test_adjacent_support_comparison_is_paired() -> None:
    joined = join_rollouts_with_distances(
        _rollout_fixture(),
        _distance_fixture(),
    )

    trajectories = aggregate_rollouts_by_trajectory(joined)

    comparisons = adjacent_support_comparisons(
        trajectories,
        support_levels=(
            "s0",
            "s1",
        ),
        shells=(
            "a0",
            "a1",
        ),
    )

    assert len(comparisons) == 2

    assert (comparisons["n_trajectories"] == 3).all()

    assert (comparisons["fraction_error_decreased"] == 0.0).all()


def test_distance_join_rejects_duplicate_keys() -> None:
    distances = _distance_fixture()

    duplicated = pd.concat(
        [
            distances,
            distances.iloc[[0]],
        ],
        ignore_index=True,
    )

    try:
        join_rollouts_with_distances(
            _rollout_fixture(),
            duplicated,
        )

    except pd.errors.MergeError:
        return

    raise AssertionError(
        "Duplicate distance keys should fail " "the many-to-one merge."
    )
