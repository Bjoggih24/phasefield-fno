"""Tests for the IC support-geometry analysis pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from phaseops.analysis.support_geometry import (
    fit_empirical_support_model,
    fit_standardized_feature_geometry,
)
from phaseops.analysis.support_pipeline import (
    aggregate_rollout_geometry_by_trajectory,
    join_rollout_metrics_with_support_scores,
    score_feature_table_across_supports,
)


def test_scoring_across_supports_adds_prefixed_columns() -> None:
    original = pd.DataFrame(
        {
            "feature": [0.0, 1.0, 2.0],
        }
    )

    wide = pd.DataFrame(
        {
            "feature": [0.0, 1.0, 2.0, 8.0, 9.0],
        }
    )

    query = pd.DataFrame(
        {
            "eval_dataset": ["stress"],
            "trajectory_index": [0],
            "feature": [8.5],
        }
    )

    common = pd.concat(
        [
            original,
            wide,
        ],
        ignore_index=True,
    )

    common_geometry = fit_standardized_feature_geometry(
        common,
        name="common",
        feature_columns=("feature",),
    )

    support_models = {
        "original_common": fit_empirical_support_model(
            original,
            geometry=common_geometry,
            name="original",
            k_neighbors=1,
        ),
        "wide_common": fit_empirical_support_model(
            wide,
            geometry=common_geometry,
            name="wide",
            k_neighbors=1,
        ),
    }

    scored = score_feature_table_across_supports(
        query,
        support_models=support_models,
    )

    assert "original_common__support_score_nn" in scored.columns

    assert "wide_common__support_score_nn" in scored.columns

    assert (
        scored.loc[0, "wide_common__support_distance_nn"]
        < scored.loc[0, "original_common__support_distance_nn"]
    )


def _make_support_score_row() -> pd.DataFrame:
    row: dict[str, float | int | str] = {
        "eval_dataset": "ood_initial_conditions",
        "trajectory_index": 7,
        "hf_ratio": 0.5,
    }

    values = {
        "original_relative": {
            "support_distance_nn": 8.0,
            "support_distance_knn_mean": 9.0,
            "support_score_nn": 4.0,
            "support_score_knn_mean": 4.5,
        },
        "wide_relative": {
            "support_distance_nn": 2.0,
            "support_distance_knn_mean": 3.0,
            "support_score_nn": 0.8,
            "support_score_knn_mean": 1.0,
        },
        "original_common": {
            "support_distance_nn": 7.0,
            "support_distance_knn_mean": 8.0,
            "support_score_nn": 3.5,
            "support_score_knn_mean": 4.0,
        },
        "wide_common": {
            "support_distance_nn": 1.5,
            "support_distance_knn_mean": 2.5,
            "support_score_nn": 0.6,
            "support_score_knn_mean": 0.9,
        },
    }

    for prefix, columns in values.items():
        for column, value in columns.items():
            row[f"{prefix}__{column}"] = value

    return pd.DataFrame([row])


def test_join_selects_support_matching_each_method() -> None:
    rollout_metrics = pd.DataFrame(
        {
            "method": [
                "original_model",
                "wide_model",
            ],
            "equation": [
                "allen_cahn",
                "allen_cahn",
            ],
            "eval_dataset": [
                "ood_initial_conditions",
                "ood_initial_conditions",
            ],
            "trajectory_index": [
                7,
                7,
            ],
            "ic_kind": [
                "random_fourier",
                "random_fourier",
            ],
            "model_relative_l2_final": [
                0.5,
                0.01,
            ],
        }
    )

    joined = join_rollout_metrics_with_support_scores(
        rollout_metrics,
        _make_support_score_row(),
        method_training_support={
            "original_model": "original",
            "wide_model": "wide",
        },
        relative_prefix_by_support={
            "original": "original_relative",
            "wide": "wide_relative",
        },
        common_prefix_by_support={
            "original": "original_common",
            "wide": "wide_common",
        },
    )

    original_row = joined[joined["method"] == "original_model"].iloc[0]

    wide_row = joined[joined["method"] == "wide_model"].iloc[0]

    assert np.isclose(
        original_row["matched_relative_support_score_nn"],
        4.0,
    )

    assert np.isclose(
        wide_row["matched_relative_support_score_nn"],
        0.8,
    )

    assert np.isclose(
        original_row["matched_common_support_score_nn"],
        3.5,
    )

    assert np.isclose(
        wide_row["matched_common_support_score_nn"],
        0.6,
    )


def test_rollout_geometry_aggregation_averages_model_seeds() -> None:
    joined = pd.DataFrame(
        {
            "method": [
                "model",
                "model",
            ],
            "equation": [
                "allen_cahn",
                "allen_cahn",
            ],
            "eval_dataset": [
                "stress",
                "stress",
            ],
            "training_support": [
                "original",
                "original",
            ],
            "trajectory_index": [
                2,
                2,
            ],
            "ic_kind": [
                "random_fourier",
                "random_fourier",
            ],
            "seed": [
                5101,
                5102,
            ],
            "model_relative_l2_final": [
                1.0,
                3.0,
            ],
            "model_relative_l2_mean": [
                0.5,
                1.5,
            ],
            "matched_relative_support_score_nn": [
                4.0,
                4.0,
            ],
            "hf_ratio": [
                0.8,
                0.8,
            ],
        }
    )

    aggregate = aggregate_rollout_geometry_by_trajectory(joined)

    assert len(aggregate) == 1

    row = aggregate.iloc[0]

    assert np.isclose(
        row["model_relative_l2_final_mean"],
        2.0,
    )

    assert row["model_relative_l2_final_count"] == 2
    assert row["n_model_seeds"] == 2

    assert np.isclose(
        row["matched_relative_support_score_nn"],
        4.0,
    )

    assert np.isclose(
        row["hf_ratio"],
        0.8,
    )
