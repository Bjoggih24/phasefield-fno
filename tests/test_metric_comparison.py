"""Tests for support-metric comparison utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd

from phaseops.analysis.metric_comparison import (
    bootstrap_spearman_interval,
    build_metric_long_table,
    cross_validated_log_linear_prediction,
    reliability_bin_table,
    spearman_correlation,
)


def _candidate_fixture() -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []

    for trajectory_index in (
        0,
        1,
    ):
        for feature_set in (
            "full",
            "reduced",
        ):
            for conditioning in (
                "global",
                "family",
            ):
                rows.append(
                    {
                        "method": "model",
                        "equation": "allen_cahn",
                        "eval_dataset": "stress",
                        "training_support": ("original"),
                        "trajectory_index": (trajectory_index),
                        "ic_kind": ("random_fourier"),
                        "feature_set": (feature_set),
                        "support_conditioning": (conditioning),
                        "support_reference_family": (
                            "all" if conditioning == "global" else "random_fourier"
                        ),
                        "model_relative_l2_final_mean": (0.1 + trajectory_index),
                        "n_model_seeds": 3,
                        "support_distance_nn": (1.0 + trajectory_index),
                        "support_distance_knn_mean": (2.0 + trajectory_index),
                        "support_score_nn": (3.0 + trajectory_index),
                        "support_score_knn_mean": (4.0 + trajectory_index),
                        "hf_ratio": (0.01 + trajectory_index),
                        "spectral_k95": (5 + trajectory_index),
                    }
                )

    return pd.DataFrame(rows)


def test_build_metric_long_table_adds_support_and_direct_candidates() -> None:
    long_table = build_metric_long_table(
        _candidate_fixture(),
        error_column=("model_relative_l2_final_mean"),
    )

    support_rows = long_table[long_table["metric_source"] == "support"]

    direct_rows = long_table[long_table["metric_source"] == "direct"]

    # Per trajectory:
    # 2 feature sets x 2 conditioning x
    # 4 support diagnostics = 16 support rows.
    assert len(support_rows) == 32

    # Two direct features for each trajectory.
    assert len(direct_rows) == 4

    assert long_table["candidate_key"].nunique() == 18

    direct_counts = direct_rows.groupby(
        [
            "trajectory_index",
            "candidate_name",
        ]
    ).size()

    assert np.all(direct_counts.to_numpy() == 1)


def test_spearman_correlation_handles_monotone_and_constant_values() -> None:
    values = np.arange(
        12,
        dtype=np.float64,
    )

    assert np.isclose(
        spearman_correlation(
            values,
            values,
        ),
        1.0,
    )

    assert np.isclose(
        spearman_correlation(
            values,
            -values,
        ),
        -1.0,
    )

    assert np.isnan(
        spearman_correlation(
            np.ones_like(values),
            values,
        )
    )


def test_bootstrap_spearman_interval_is_reproducible() -> None:
    x = np.arange(
        20,
        dtype=np.float64,
    )

    y = x**2

    first = bootstrap_spearman_interval(
        x,
        y,
        n_bootstrap=100,
        seed=123,
    )

    second = bootstrap_spearman_interval(
        x,
        y,
        n_bootstrap=100,
        seed=123,
    )

    assert first == second

    assert np.isclose(
        first["spearman_rho"],
        1.0,
    )

    assert first["spearman_ci_low"] <= 1.0

    assert first["spearman_ci_high"] >= 1.0 - 1.0e-12

    assert first["n_bootstrap_valid"] == 100


def test_cross_validated_log_linear_prediction_beats_baseline() -> None:
    diagnostic = np.linspace(
        0.0,
        10.0,
        100,
    )

    error = 10.0 ** (-3.0 + 0.4 * np.log1p(diagnostic))

    summary = cross_validated_log_linear_prediction(
        diagnostic,
        error,
        n_splits=5,
        seed=123,
    )

    assert summary["n_splits"] == 5

    assert summary["mae_improvement_log10"] > 0.0

    assert summary["rmse_improvement_log10"] > 0.0

    assert summary["cv_r2_against_baseline"] > 0.99


def test_reliability_bins_are_ordered_and_cover_all_rows() -> None:
    table = pd.DataFrame(
        {
            "method": ["model"] * 20,
            "candidate_key": (["candidate"] * 20),
            "diagnostic_value": np.arange(
                20,
                dtype=np.float64,
            ),
            "rollout_error": (
                np.arange(
                    20,
                    dtype=np.float64,
                )
                ** 2
            ),
        }
    )

    bins = reliability_bin_table(
        table,
        group_columns=(
            "method",
            "candidate_key",
        ),
        n_bins=5,
    )

    assert len(bins) == 5
    assert bins["n"].sum() == 20

    assert bins["diagnostic_median"].is_monotonic_increasing

    assert bins["error_median"].is_monotonic_increasing
