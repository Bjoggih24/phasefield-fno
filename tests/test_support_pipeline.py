"""Tests for the IC support-geometry analysis pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phaseops.analysis.support_geometry import (
    fit_empirical_support_model,
    fit_standardized_feature_geometry,
)
from phaseops.analysis.support_pipeline import (
    aggregate_rollout_geometry_by_trajectory,
    fit_family_conditioned_support_models,
    join_rollout_metrics_with_support_scores,
    score_feature_table_across_supports,
    score_feature_table_against_family_support,
)
from scripts import build_ac_support_metric_candidates as candidates


def test_candidate_builder_writes_pooled_geometry_and_matched_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    features = tmp_path / "features"
    features.mkdir()
    rollouts = tmp_path / "rollout_geometry"
    rollouts.mkdir()
    methods = {"model": {"training_support": "wide"}}
    (tmp_path / "support_geometry_summary.json").write_text(
        json.dumps({"methods": methods}), encoding="utf-8"
    )

    # Six rows per cloud allow five neighbors after leave-one-out exclusion.
    values = np.arange(12) / 12
    rows = pd.DataFrame({name: values for name in candidates.IC_FEATURE_SETS["full"]})
    rows["ic_kind"] = "random_fourier"
    rows.iloc[:6].to_csv(features / "original_train.csv", index=False)
    rows.iloc[6:].to_csv(features / "wide_train.csv", index=False)
    query = rows.tail(1).assign(trajectory_index=0)
    for name in candidates.EVALUATION_FEATURE_FILES:
        query.assign(eval_dataset=name).to_csv(features / f"{name}.csv", index=False)
    query.assign(
        eval_dataset="id",
        method="model",
        equation="allen_cahn",
        seed=1,
        model_relative_l2_final=0.2,
    ).to_csv(rollouts / "selected_rollout_metrics_by_seed.csv", index=False)

    monkeypatch.setattr(sys, "argv", ["builder", "--analysis-root", str(tmp_path)])
    candidates.main()
    output = tmp_path / "candidates"
    spec = json.loads((output / "metric_candidate_specifications.json").read_text())
    geometry = spec["feature_sets"]["reduced"]["geometry"]
    assert geometry["n_fit_rows"] == 12
    np.testing.assert_allclose(geometry["mean"], values.mean())
    scores = pd.read_csv(output / "rollout_metric_candidates_by_trajectory.csv")
    assert len(scores) == 2 * len(candidates.IC_FEATURE_SETS)
    assert (scores["training_support"] == "wide").all()
    assert (scores["support_distance_nn"] == 0).all()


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


def test_family_conditioned_distance_uses_only_same_family() -> None:
    reference = pd.DataFrame(
        {
            "ic_kind": [
                "family_a",
                "family_a",
                "family_b",
                "family_b",
            ],
            "feature": [
                0.0,
                1.0,
                9.0,
                10.0,
            ],
        }
    )

    query = pd.DataFrame(
        {
            "eval_dataset": ["stress"],
            "trajectory_index": [0],
            "ic_kind": ["family_a"],
            "feature": [9.5],
        }
    )

    geometry = fit_standardized_feature_geometry(
        reference,
        name="common",
        feature_columns=("feature",),
    )

    global_support = fit_empirical_support_model(
        reference,
        geometry=geometry,
        name="global",
        k_neighbors=1,
    )

    family_supports = fit_family_conditioned_support_models(
        reference,
        geometry=geometry,
        name_prefix="family",
        k_neighbors=1,
    )

    global_score = score_feature_table_across_supports(
        query,
        support_models={
            "global": global_support,
        },
    )

    family_score = score_feature_table_against_family_support(
        query,
        family_support_models=(family_supports),
    )

    assert (
        family_score.loc[
            0,
            "support_distance_nn",
        ]
        > global_score.loc[
            0,
            "global__support_distance_nn",
        ]
    )

    assert (
        family_score.loc[
            0,
            "support_reference_family",
        ]
        == "family_a"
    )


def test_family_conditioned_scoring_preserves_query_order() -> None:
    reference = pd.DataFrame(
        {
            "ic_kind": [
                "family_a",
                "family_a",
                "family_b",
                "family_b",
            ],
            "feature": [
                0.0,
                1.0,
                9.0,
                10.0,
            ],
        }
    )

    query = pd.DataFrame(
        {
            "eval_dataset": [
                "stress",
                "stress",
            ],
            "trajectory_index": [
                10,
                11,
            ],
            "ic_kind": [
                "family_b",
                "family_a",
            ],
            "feature": [
                9.5,
                0.5,
            ],
        }
    )

    geometry = fit_standardized_feature_geometry(
        reference,
        name="common",
        feature_columns=("feature",),
    )

    family_supports = fit_family_conditioned_support_models(
        reference,
        geometry=geometry,
        name_prefix="family",
        k_neighbors=1,
    )

    scored = score_feature_table_against_family_support(
        query,
        family_support_models=(family_supports),
    )

    assert scored["trajectory_index"].tolist() == [
        10,
        11,
    ]

    assert scored["support_reference_family"].tolist() == [
        "family_b",
        "family_a",
    ]

    assert np.all(scored["support_distance_nn"].to_numpy() > 0.0)


def test_family_conditioned_scoring_rejects_unseen_family() -> None:
    reference = pd.DataFrame(
        {
            "ic_kind": [
                "family_a",
                "family_a",
            ],
            "feature": [
                0.0,
                1.0,
            ],
        }
    )

    query = pd.DataFrame(
        {
            "eval_dataset": ["stress"],
            "trajectory_index": [0],
            "ic_kind": ["family_b"],
            "feature": [0.5],
        }
    )

    geometry = fit_standardized_feature_geometry(
        reference,
        name="common",
        feature_columns=("feature",),
    )

    family_supports = fit_family_conditioned_support_models(
        reference,
        geometry=geometry,
        name_prefix="family",
        k_neighbors=1,
    )

    try:
        score_feature_table_against_family_support(
            query,
            family_support_models=(family_supports),
        )
    except ValueError as exc:
        assert "family_b" in str(exc)
    else:
        raise AssertionError("Expected an error for an unseen IC family.")


def test_rollout_aggregation_supports_candidate_groups() -> None:
    joined = pd.DataFrame(
        {
            "method": [
                "model",
                "model",
                "model",
                "model",
            ],
            "equation": [
                "allen_cahn",
                "allen_cahn",
                "allen_cahn",
                "allen_cahn",
            ],
            "eval_dataset": [
                "stress",
                "stress",
                "stress",
                "stress",
            ],
            "training_support": [
                "original",
                "original",
                "original",
                "original",
            ],
            "trajectory_index": [
                2,
                2,
                2,
                2,
            ],
            "ic_kind": [
                "random_fourier",
                "random_fourier",
                "random_fourier",
                "random_fourier",
            ],
            "feature_set": [
                "full",
                "full",
                "reduced",
                "reduced",
            ],
            "support_conditioning": [
                "family",
                "family",
                "family",
                "family",
            ],
            "seed": [
                5101,
                5102,
                5101,
                5102,
            ],
            "model_relative_l2_final": [
                1.0,
                3.0,
                2.0,
                4.0,
            ],
            "support_distance_nn": [
                5.0,
                5.0,
                4.0,
                4.0,
            ],
            "support_distance_knn_mean": [
                6.0,
                6.0,
                5.0,
                5.0,
            ],
            "support_radius_nn": [
                1.0,
                1.0,
                0.8,
                0.8,
            ],
            "support_radius_knn_mean": [
                1.5,
                1.5,
                1.25,
                1.25,
            ],
            "support_score_nn": [
                5.0,
                5.0,
                5.0,
                5.0,
            ],
            "support_score_knn_mean": [
                4.0,
                4.0,
                4.0,
                4.0,
            ],
            "support_reference_family": [
                "random_fourier",
                "random_fourier",
                "random_fourier",
                "random_fourier",
            ],
        }
    )

    aggregate = aggregate_rollout_geometry_by_trajectory(
        joined,
        additional_group_columns=(
            "feature_set",
            "support_conditioning",
        ),
    )

    assert len(aggregate) == 2

    full_row = aggregate[aggregate["feature_set"] == "full"].iloc[0]

    reduced_row = aggregate[aggregate["feature_set"] == "reduced"].iloc[0]

    assert np.isclose(
        full_row["model_relative_l2_final_mean"],
        2.0,
    )

    assert np.isclose(
        reduced_row["model_relative_l2_final_mean"],
        3.0,
    )

    assert full_row["n_model_seeds"] == 2
    assert reduced_row["n_model_seeds"] == 2

    assert np.isclose(
        full_row["support_distance_nn"],
        5.0,
    )

    assert np.isclose(
        reduced_row["support_distance_nn"],
        4.0,
    )

    assert full_row["support_reference_family"] == "random_fourier"

    assert reduced_row["support_reference_family"] == "random_fourier"

    expected_support_columns = {
        "support_distance_nn",
        "support_distance_knn_mean",
        "support_radius_nn",
        "support_radius_knn_mean",
        "support_score_nn",
        "support_score_knn_mean",
    }

    assert expected_support_columns.issubset(aggregate.columns)

    assert np.isclose(
        full_row["support_distance_knn_mean"],
        6.0,
    )

    assert np.isclose(
        reduced_row["support_distance_knn_mean"],
        5.0,
    )

    assert np.isclose(
        full_row["support_radius_nn"],
        1.0,
    )

    assert np.isclose(
        reduced_row["support_radius_nn"],
        0.8,
    )

    assert np.isclose(
        full_row["support_radius_knn_mean"],
        1.5,
    )

    assert np.isclose(
        reduced_row["support_radius_knn_mean"],
        1.25,
    )

    assert np.isclose(
        full_row["support_score_nn"],
        5.0,
    )

    assert np.isclose(
        reduced_row["support_score_nn"],
        5.0,
    )

    assert np.isclose(
        full_row["support_score_knn_mean"],
        4.0,
    )

    assert np.isclose(
        reduced_row["support_score_knn_mean"],
        4.0,
    )


def test_family_scoring_allows_degenerate_normalization() -> None:
    geometry_reference = pd.DataFrame(
        {
            "ic_kind": [
                "family_a",
                "family_a",
                "family_b",
                "family_b",
            ],
            "feature": [
                0.0,
                0.0,
                1.0,
                2.0,
            ],
        }
    )

    query = pd.DataFrame(
        {
            "eval_dataset": [
                "stress",
            ],
            "trajectory_index": [
                0,
            ],
            "ic_kind": [
                "family_a",
            ],
            "feature": [
                1.0,
            ],
        }
    )

    geometry = fit_standardized_feature_geometry(
        geometry_reference,
        name="common",
        feature_columns=("feature",),
    )

    family_supports = fit_family_conditioned_support_models(
        geometry_reference,
        geometry=geometry,
        name_prefix="family",
        calibration_quantile=0.95,
        k_neighbors=1,
    )

    scored = score_feature_table_against_family_support(
        query,
        family_support_models=(family_supports),
    )

    assert (
        scored.loc[
            0,
            "support_distance_nn",
        ]
        > 0.0
    )

    assert np.isclose(
        scored.loc[
            0,
            "support_radius_nn",
        ],
        0.0,
    )

    assert np.isnan(
        scored.loc[
            0,
            "support_score_nn",
        ]
    )
