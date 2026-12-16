"""Tests for initial-condition support-geometry features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from phaseops.analysis.support_geometry import (
    IC_FEATURE_SETS,
    PRIMARY_IC_FEATURE_COLUMNS,
    build_initial_condition_feature_table,
    extract_initial_condition_features,
    fit_empirical_support_model,
    fit_standardized_feature_geometry,
    one_sided_parseval_power,
    pairwise_euclidean_distances,
    periodic_total_variation,
    score_feature_table_against_support,
    standardize_feature_table,
)
from phaseops.data.generate import TrajectoryDataset
from phaseops.data.splits import SplitIndices
from phaseops.grids import PeriodicGrid1D
from scripts.analyze_rollout_failure_modes import spectral_features


def test_failure_diagnostic_handles_dc_and_uses_unweighted_fft_bins() -> None:
    grid = PeriodicGrid1D(n=128)
    constant = np.ones(grid.n)
    assert spectral_features(constant, cutoff=18)["dominant_mode"] == 0

    u = constant + np.cos(2 * np.pi * 20 * grid.x)
    diagnostic = spectral_features(u, cutoff=18)
    assert diagnostic["dominant_mode"] == 20
    assert np.isclose(diagnostic["hf_ratio_k_gt_18"], 1 / 5)
    features = extract_initial_condition_features(
        u, grid=grid, high_frequency_cutoff=18
    )
    assert np.isclose(features["hf_ratio"], 1 / 3)


def test_constant_field_has_only_zero_mode() -> None:
    grid = PeriodicGrid1D(n=128, length=1.0)
    value = 0.25
    u = value * np.ones(grid.n)

    features = extract_initial_condition_features(
        u,
        grid=grid,
        high_frequency_cutoff=18,
    )

    assert np.isclose(features["total_spectral_power"], value**2)
    assert np.isclose(features["hf_power"], 0.0, atol=1e-14)
    assert np.isclose(features["hf_ratio"], 0.0, atol=1e-14)
    assert np.isclose(features["gradient_l2"], 0.0, atol=1e-12)
    assert np.isclose(features["total_variation"], 0.0, atol=1e-14)
    assert np.isclose(features["spectral_centroid"], 0.0, atol=1e-14)
    assert features["spectral_k95"] == 0
    assert features["dominant_mode"] == 0
    assert np.isclose(features["max_abs"], value)
    assert np.isclose(features["mean"], value)
    assert np.isclose(features["std"], 0.0, atol=1e-14)


def test_single_fourier_mode_has_expected_spectral_features() -> None:
    grid = PeriodicGrid1D(n=128, length=1.0)
    mode = 12
    u = np.sin(2.0 * np.pi * mode * grid.x / grid.length)

    features = extract_initial_condition_features(
        u,
        grid=grid,
        high_frequency_cutoff=10,
    )

    expected_gradient_l2 = 2.0 * np.pi * mode / np.sqrt(2.0)

    assert np.isclose(
        features["total_spectral_power"],
        0.5,
        rtol=1e-12,
        atol=1e-12,
    )
    assert np.isclose(
        features["hf_power"],
        0.5,
        rtol=1e-12,
        atol=1e-12,
    )
    assert np.isclose(features["hf_ratio"], 1.0, atol=1e-12)
    assert np.isclose(features["spectral_centroid"], mode, atol=1e-12)
    assert features["spectral_k95"] == mode
    assert features["dominant_mode"] == mode
    assert np.isclose(
        features["gradient_l2"],
        expected_gradient_l2,
        rtol=1e-11,
        atol=1e-11,
    )


def test_one_sided_power_satisfies_discrete_parseval_identity() -> None:
    grid = PeriodicGrid1D(n=127, length=2.0)
    rng = np.random.default_rng(1234)
    u = rng.normal(size=grid.n)

    _, power = one_sided_parseval_power(u, grid=grid)

    expected_mean_square = float(np.mean(u**2))

    assert np.isclose(
        np.sum(power),
        expected_mean_square,
        rtol=1e-12,
        atol=1e-12,
    )


def test_periodic_total_variation_includes_wraparound() -> None:
    grid = PeriodicGrid1D(n=4, length=1.0)
    u = np.array([0.0, 1.0, 0.0, -1.0])

    variation = periodic_total_variation(u, grid=grid)

    assert np.isclose(variation, 4.0)


def _make_small_trajectory_dataset() -> TrajectoryDataset:
    grid = PeriodicGrid1D(n=64, length=1.0)

    trajectories = np.stack(
        [
            np.ones(grid.n),
            np.sin(2.0 * np.pi * 4 * grid.x),
            np.sin(2.0 * np.pi * 12 * grid.x),
        ],
        axis=0,
    )[:, None, :]

    metadata = {
        "grid": {
            "n": grid.n,
            "length": grid.length,
            "dx": grid.dx,
        },
        "trajectory_metadata": [
            {
                "trajectory_index": 0,
                "seed": 100,
                "epsilon": 0.04,
                "mobility": 1.0,
                "initial_condition": {
                    "kind": "smooth_random",
                    "parameters": {
                        "modes": 1,
                    },
                },
            },
            {
                "trajectory_index": 1,
                "seed": 101,
                "epsilon": 0.05,
                "mobility": 1.0,
                "initial_condition": {
                    "kind": "random_fourier",
                    "parameters": {
                        "min_mode": 4,
                        "max_mode": 4,
                    },
                },
            },
            {
                "trajectory_index": 2,
                "seed": 102,
                "epsilon": 0.06,
                "mobility": 1.0,
                "initial_condition": {
                    "kind": "random_fourier",
                    "parameters": {
                        "min_mode": 12,
                        "max_mode": 12,
                    },
                },
            },
        ],
    }

    return TrajectoryDataset(
        equation="allen_cahn",
        trajectories=trajectories,
        x=grid.x,
        t=np.array([0.0]),
        epsilons=np.array([0.04, 0.05, 0.06]),
        mobilities=np.ones(3),
        seeds=np.array([100, 101, 102], dtype=np.int64),
        splits=SplitIndices(
            train=np.array([0], dtype=np.int64),
            val=np.array([1], dtype=np.int64),
            test=np.array([2], dtype=np.int64),
        ),
        metadata=metadata,
    )


def test_feature_table_uses_only_requested_trajectory_indices() -> None:
    dataset = _make_small_trajectory_dataset()

    table = build_initial_condition_feature_table(
        dataset,
        indices=[0, 2],
        dataset_name="small_test",
        split_name="selected",
        high_frequency_cutoff=10,
    )

    assert table["trajectory_index"].tolist() == [0, 2]
    assert table["dataset"].tolist() == ["small_test", "small_test"]
    assert table["split"].tolist() == ["selected", "selected"]
    assert table["ic_kind"].tolist() == [
        "smooth_random",
        "random_fourier",
    ]

    assert np.isnan(table.loc[0, "ic_param_max_mode"])
    assert table.loc[1, "ic_param_max_mode"] == 12

    assert np.isclose(table.loc[0, "hf_ratio"], 0.0)
    assert np.isclose(table.loc[1, "hf_ratio"], 1.0)

    for column in PRIMARY_IC_FEATURE_COLUMNS:
        assert column in table.columns


def test_invalid_high_frequency_cutoff_raises() -> None:
    grid = PeriodicGrid1D(n=64, length=1.0)
    u = np.zeros(grid.n)

    try:
        extract_initial_condition_features(
            u,
            grid=grid,
            high_frequency_cutoff=33,
        )
    except ValueError as exc:
        assert "Nyquist mode" in str(exc)
    else:
        raise AssertionError("Expected ValueError for cutoff above Nyquist mode.")


def test_standardized_geometry_centers_and_scales_reference_features() -> None:
    table = pd.DataFrame(
        {
            "feature_a": [0.0, 1.0, 2.0, 3.0],
            "feature_b": [2.0, 4.0, 6.0, 8.0],
        }
    )

    geometry = fit_standardized_feature_geometry(
        table,
        name="test_geometry",
        feature_columns=("feature_a", "feature_b"),
    )

    transformed = standardize_feature_table(
        table,
        geometry=geometry,
    )

    np.testing.assert_allclose(
        np.mean(transformed, axis=0),
        np.zeros(2),
        atol=1e-12,
        rtol=0.0,
    )

    np.testing.assert_allclose(
        np.std(transformed, axis=0, ddof=0),
        np.ones(2),
        atol=1e-12,
        rtol=0.0,
    )

    assert geometry.feature_columns == (
        "feature_a",
        "feature_b",
    )
    assert geometry.dropped_feature_columns == ()
    assert geometry.n_fit_rows == 4


def test_standardized_geometry_drops_constant_features() -> None:
    table = pd.DataFrame(
        {
            "varying": [0.0, 1.0, 2.0, 3.0],
            "constant": [5.0, 5.0, 5.0, 5.0],
        }
    )

    geometry = fit_standardized_feature_geometry(
        table,
        name="drop_constant",
        feature_columns=("varying", "constant"),
    )

    assert geometry.feature_columns == ("varying",)
    assert geometry.dropped_feature_columns == ("constant",)

    transformed = standardize_feature_table(
        table,
        geometry=geometry,
    )

    assert transformed.shape == (4, 1)


def test_pairwise_euclidean_distances_matches_known_values() -> None:
    query = np.array(
        [
            [0.0, 0.0],
            [3.0, 4.0],
        ]
    )

    reference = np.array(
        [
            [0.0, 0.0],
            [0.0, 4.0],
        ]
    )

    distances = pairwise_euclidean_distances(
        query,
        reference,
    )

    expected = np.array(
        [
            [0.0, 4.0],
            [5.0, 3.0],
        ]
    )

    np.testing.assert_allclose(
        distances,
        expected,
        atol=1e-12,
        rtol=0.0,
    )


def test_empirical_support_score_increases_for_distant_queries() -> None:
    reference = pd.DataFrame(
        {
            "feature": [0.0, 1.0, 2.0, 3.0, 4.0],
        }
    )

    query = pd.DataFrame(
        {
            "label": ["near", "far"],
            "feature": [2.1, 10.0],
        }
    )

    geometry = fit_standardized_feature_geometry(
        reference,
        name="one_dimensional",
        feature_columns=("feature",),
    )

    support_model = fit_empirical_support_model(
        reference,
        geometry=geometry,
        name="reference_cloud",
        calibration_quantile=0.95,
        k_neighbors=2,
    )

    scored = score_feature_table_against_support(
        query,
        support_model=support_model,
    )

    near = scored.loc[scored["label"] == "near"].iloc[0]
    far = scored.loc[scored["label"] == "far"].iloc[0]

    assert near["support_distance_nn"] < far["support_distance_nn"]
    assert near["support_distance_knn_mean"] < far["support_distance_knn_mean"]
    assert near["support_score_nn"] < far["support_score_nn"]
    assert near["support_score_knn_mean"] < far["support_score_knn_mean"]


def test_common_geometry_compares_distances_to_different_clouds() -> None:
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

    common_reference = pd.concat(
        [
            original,
            wide,
        ],
        ignore_index=True,
    )

    query = pd.DataFrame(
        {
            "feature": [8.5],
        }
    )

    common_geometry = fit_standardized_feature_geometry(
        common_reference,
        name="common",
        feature_columns=("feature",),
    )

    original_support = fit_empirical_support_model(
        original,
        geometry=common_geometry,
        name="original",
        k_neighbors=1,
    )

    wide_support = fit_empirical_support_model(
        wide,
        geometry=common_geometry,
        name="wide",
        k_neighbors=1,
    )

    original_score = score_feature_table_against_support(
        query,
        support_model=original_support,
    )

    wide_score = score_feature_table_against_support(
        query,
        support_model=wide_support,
    )

    assert (
        wide_score.loc[0, "support_distance_nn"]
        < original_score.loc[0, "support_distance_nn"]
    )


def test_excluding_aligned_self_recovers_leave_one_out_distances() -> None:
    reference = pd.DataFrame(
        {
            "feature": [0.0, 1.0, 2.0, 3.0],
        }
    )

    geometry = fit_standardized_feature_geometry(
        reference,
        name="self_exclusion",
        feature_columns=("feature",),
    )

    support_model = fit_empirical_support_model(
        reference,
        geometry=geometry,
        name="reference",
        k_neighbors=1,
    )

    ordinary_scores = score_feature_table_against_support(
        reference,
        support_model=support_model,
        exclude_aligned_self=False,
    )

    leave_one_out_scores = score_feature_table_against_support(
        reference,
        support_model=support_model,
        exclude_aligned_self=True,
    )

    np.testing.assert_allclose(
        ordinary_scores["support_distance_nn"].to_numpy(),
        np.zeros(len(reference)),
        atol=1e-12,
        rtol=0.0,
    )

    np.testing.assert_allclose(
        leave_one_out_scores["support_distance_nn"].to_numpy(),
        support_model.leave_one_out_nearest_distances,
        atol=1e-12,
        rtol=0.0,
    )

    assert np.all(leave_one_out_scores["support_distance_nn"].to_numpy() > 0.0)


def test_metric_candidate_feature_sets_are_well_formed() -> None:
    expected_names = {
        "full",
        "reduced",
        "spectral",
        "hf_ratio_only",
        "spectral_k95_only",
    }

    assert set(IC_FEATURE_SETS) == expected_names

    full_features = set(IC_FEATURE_SETS["full"])

    for name, columns in IC_FEATURE_SETS.items():
        assert len(columns) > 0
        assert len(set(columns)) == len(columns)

        if name != "full":
            assert set(columns).issubset(full_features)


def test_pairwise_distance_resolves_nearby_distinct_points() -> None:
    query = np.array(
        [
            [1.0, 1.0],
        ]
    )

    reference = np.array(
        [
            [
                1.0 + 1.0e-10,
                1.0 - 1.0e-10,
            ],
        ]
    )

    distances = pairwise_euclidean_distances(
        query,
        reference,
    )

    expected = np.sqrt(2.0) * 1.0e-10

    assert distances[0, 0] > 0.0

    assert np.isclose(
        distances[0, 0],
        expected,
        rtol=1.0e-6,
        atol=0.0,
    )


def test_degenerate_support_retains_raw_distance() -> None:
    geometry_reference = pd.DataFrame(
        {
            "feature": [
                0.0,
                1.0,
                2.0,
            ],
        }
    )

    degenerate_reference = pd.DataFrame(
        {
            "feature": [
                0.0,
                0.0,
                0.0,
            ],
        }
    )

    query = pd.DataFrame(
        {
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

    support_model = fit_empirical_support_model(
        degenerate_reference,
        geometry=geometry,
        name="degenerate",
        calibration_quantile=0.95,
        k_neighbors=1,
    )

    assert np.isclose(
        support_model.nearest_radius,
        0.0,
    )

    assert np.isclose(
        support_model.knn_mean_radius,
        0.0,
    )

    scored = score_feature_table_against_support(
        query,
        support_model=support_model,
    )

    assert (
        scored.loc[
            0,
            "support_distance_nn",
        ]
        > 0.0
    )

    assert np.isnan(
        scored.loc[
            0,
            "support_score_nn",
        ]
    )

    assert np.isnan(
        scored.loc[
            0,
            "support_score_knn_mean",
        ]
    )
