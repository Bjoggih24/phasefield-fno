"""Tests for formal support-ladder inference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phaseops.analysis.support_ladder import workflow
from phaseops.analysis.support_ladder.reliability import (
    add_shared_stratified_folds,
    bootstrap_shell_controlled_correlations,
    build_design_matrix,
    compare_reliability_models,
    exact_binomial_interval,
    paired_support_bootstrap,
)


def _fixture() -> pd.DataFrame:
    rows = []

    for shell_index, shell in enumerate(
        (
            "a0",
            "a1",
            "a2",
            "a3",
            "a4",
        )
    ):
        for trajectory_index in range(20):
            for support_index, support in enumerate(
                (
                    "s0",
                    "s1",
                    "s2",
                    "s3",
                )
            ):
                distance = (
                    0.2 + shell_index + 0.05 * trajectory_index - 0.15 * support_index
                )

                log_error = -3.0 + 0.8 * np.log1p(distance) + 0.1 * support_index

                error = 10.0**log_error

                rows.append(
                    {
                        "shell": shell,
                        "trajectory_index": (trajectory_index),
                        "support_level": (support),
                        "support_distance_knn_mean": (distance),
                        "model_relative_l2_final_seed_mean": (error),
                        "model_relative_l2_mean_seed_mean": (0.8 * error),
                        "model_relative_l2_max_seed_mean": (1.2 * error),
                    }
                )

    return pd.DataFrame(rows)


def test_folds_are_shared_across_supports() -> None:
    folded = add_shared_stratified_folds(
        _fixture(),
        n_splits=5,
        seed=123,
    )

    counts = folded.groupby(
        [
            "shell",
            "trajectory_index",
        ]
    )["cv_fold"].nunique()

    assert (counts == 1).all()

    assert set(folded["cv_fold"]) == {
        0,
        1,
        2,
        3,
        4,
    }


def test_interaction_design_has_expected_columns() -> None:
    design, names = build_design_matrix(
        _fixture(),
        model_name=("distance_by_support_plus_shell"),
    )

    assert design.shape[0] == len(_fixture())

    assert "log1p_distance:support_s3" in names

    assert "shell_a4" in names


def test_distance_models_beat_intercept() -> None:
    summary, _ = compare_reliability_models(
        _fixture(),
        n_splits=5,
        seed=123,
    )

    final = summary.loc[summary["target"] == "final_error"].set_index("model_name")

    assert (
        final.loc[
            "distance_plus_support",
            "cv_rmse_log10",
        ]
        < final.loc[
            "intercept_only",
            "cv_rmse_log10",
        ]
    )


def test_paired_bootstrap_is_reproducible() -> None:
    table = _fixture().copy()

    table.loc[
        table["support_level"] == "s1",
        "model_relative_l2_final_seed_mean",
    ] *= 0.5

    first = paired_support_bootstrap(
        table,
        target_columns={"final_error": ("model_relative_l2_final_seed_mean")},
        n_bootstrap=100,
        seed=321,
    )

    second = paired_support_bootstrap(
        table,
        target_columns={"final_error": ("model_relative_l2_final_seed_mean")},
        n_bootstrap=100,
        seed=321,
    )

    pd.testing.assert_frame_equal(
        first,
        second,
    )


def test_shell_controlled_correlation_is_positive() -> None:
    result = bootstrap_shell_controlled_correlations(
        _fixture(),
        target_columns={"final_error": ("model_relative_l2_final_seed_mean")},
        n_bootstrap=100,
        seed=123,
    )

    assert (result["shell_controlled_spearman"] > 0.5).all()


def test_exact_binomial_interval_handles_boundaries() -> None:
    zero_low, zero_high = exact_binomial_interval(
        0,
        128,
    )

    full_low, full_high = exact_binomial_interval(
        128,
        128,
    )

    assert zero_low == 0.0
    assert 0.0 < zero_high < 0.05

    assert 0.95 < full_low < 1.0
    assert full_high == 1.0


def test_reliability_summary_reports_best_cross_validated_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(workflow, "SUPPORT_LADDER_ROOT", tmp_path)
    rollouts = tmp_path / "rollouts"
    rollouts.mkdir()
    _fixture().to_csv(
        rollouts / "support_ladder_rollouts_by_trajectory.csv", index=False
    )
    path = workflow.run_reliability_analysis(
        n_paired_bootstrap=5, n_correlation_bootstrap=5
    )
    summary = json.loads(path.read_text(encoding="utf-8"))
    selected = summary["best_cross_validated_models"]
    comparison = pd.read_csv(path.parent / "reliability_model_comparison.csv")
    minima = comparison.groupby("target")["cv_rmse_log10"].min()
    assert len(selected) == len(minima) == 3
    assert {row["target"]: row["cv_rmse_log10"] for row in selected} == pytest.approx(
        minima.to_dict()
    )
