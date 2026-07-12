"""Tests for initial-condition support-geometry features."""

from __future__ import annotations

import numpy as np

from phaseops.analysis.support_geometry import (
    PRIMARY_IC_FEATURE_COLUMNS,
    build_initial_condition_feature_table,
    extract_initial_condition_features,
    one_sided_parseval_power,
    periodic_total_variation,
)
from phaseops.data.generate import TrajectoryDataset
from phaseops.data.splits import SplitIndices
from phaseops.grids import PeriodicGrid1D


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
