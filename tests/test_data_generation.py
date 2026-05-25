"""Tests for data generation and storage."""

from __future__ import annotations

import numpy as np

from phaseops.data.generate import DataGenerationConfig, generate_trajectory_dataset
from phaseops.data.storage import load_trajectory_dataset, save_trajectory_dataset


def test_generate_small_allen_cahn_dataset() -> None:
    config = DataGenerationConfig(
        equation="allen_cahn",
        output_path="unused.npz",
        seed=123,
        n_trajectories=4,
        grid_n=32,
        grid_length=1.0,
        dt=1e-4,
        n_steps=10,
        save_every=5,
        params={
            "epsilon": 0.05,
            "mobility": 1.0,
        },
        initial_condition={
            "kind": "smooth_random",
            "modes_min": 2,
            "modes_max": 4,
            "amplitude_min": 0.1,
            "amplitude_max": 0.2,
            "mean_min": -0.05,
            "mean_max": 0.05,
        },
        splits={
            "train": 0.5,
            "val": 0.25,
            "test": 0.25,
        },
    )

    dataset = generate_trajectory_dataset(config)

    assert dataset.equation == "allen_cahn"
    assert dataset.trajectories.shape == (4, 3, 32)
    assert dataset.x.shape == (32,)
    assert dataset.t.shape == (3,)
    assert dataset.epsilons.shape == (4,)
    assert dataset.splits.n_total == 4
    assert np.isfinite(dataset.trajectories).all()


def test_generate_small_cahn_hilliard_dataset() -> None:
    config = DataGenerationConfig(
        equation="cahn_hilliard",
        output_path="unused.npz",
        seed=456,
        n_trajectories=4,
        grid_n=32,
        grid_length=1.0,
        dt=1e-6,
        n_steps=10,
        save_every=5,
        params={
            "epsilon": 0.05,
            "mobility": 1.0,
        },
        initial_condition={
            "kind": "small_random_perturbation",
            "base_min": -0.05,
            "base_max": 0.05,
            "amplitude_min": 0.01,
            "amplitude_max": 0.02,
        },
        splits={
            "train": 0.5,
            "val": 0.25,
            "test": 0.25,
        },
    )

    dataset = generate_trajectory_dataset(config)

    assert dataset.equation == "cahn_hilliard"
    assert dataset.trajectories.shape == (4, 3, 32)
    assert np.isfinite(dataset.trajectories).all()


def test_save_and_load_dataset_roundtrip(tmp_path) -> None:
    config = DataGenerationConfig(
        equation="allen_cahn",
        output_path=str(tmp_path / "dataset.npz"),
        seed=123,
        n_trajectories=4,
        grid_n=32,
        grid_length=1.0,
        dt=1e-4,
        n_steps=10,
        save_every=5,
        params={
            "epsilon": 0.05,
            "mobility": 1.0,
        },
        initial_condition={
            "kind": "smooth_random",
            "modes_min": 2,
            "modes_max": 4,
            "amplitude_min": 0.1,
            "amplitude_max": 0.2,
            "mean_min": -0.05,
            "mean_max": 0.05,
        },
        splits={
            "train": 0.5,
            "val": 0.25,
            "test": 0.25,
        },
    )

    dataset = generate_trajectory_dataset(config)

    save_path = tmp_path / "dataset.npz"
    save_trajectory_dataset(save_path, dataset)

    loaded = load_trajectory_dataset(save_path)

    assert loaded.equation == dataset.equation
    np.testing.assert_allclose(loaded.trajectories, dataset.trajectories)
    np.testing.assert_allclose(loaded.x, dataset.x)
    np.testing.assert_allclose(loaded.t, dataset.t)
    np.testing.assert_allclose(loaded.epsilons, dataset.epsilons)
    np.testing.assert_array_equal(loaded.seeds, dataset.seeds)
    np.testing.assert_array_equal(loaded.splits.train, dataset.splits.train)
    np.testing.assert_array_equal(loaded.splits.val, dataset.splits.val)
    np.testing.assert_array_equal(loaded.splits.test, dataset.splits.test)
