"""Tests for data generation and storage."""

from __future__ import annotations

import numpy as np
import pytest

from phaseops.data.generate import (
    DataGenerationConfig,
    generate_trajectory_dataset,
    make_initial_condition,
    sample_initial_condition,
    summarize_dataset,
)
from phaseops.data.storage import load_trajectory_dataset, save_trajectory_dataset
from phaseops.grids import PeriodicGrid1D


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


def test_generate_dataset_with_random_fourier_initial_condition() -> None:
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
            "kind": "random_fourier",
            "min_mode": 2,
            "max_mode": 6,
            "amplitude": [0.1, 0.2],
            "mean": [-0.05, 0.05],
            "spectral_decay": 1.0,
        },
        splits={
            "train": 0.5,
            "val": 0.25,
            "test": 0.25,
        },
    )

    dataset = generate_trajectory_dataset(config)

    assert dataset.trajectories.shape == (4, 3, 32)
    assert np.isfinite(dataset.trajectories).all()

    trajectory_metadata = dataset.metadata["trajectory_metadata"]
    assert len(trajectory_metadata) == 4

    kinds = {item["initial_condition"]["kind"] for item in trajectory_metadata}
    assert kinds == {"random_fourier"}


def test_generate_dataset_with_mixture_initial_condition() -> None:
    config = DataGenerationConfig(
        equation="allen_cahn",
        output_path="unused.npz",
        seed=321,
        n_trajectories=8,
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
            "kind": "mixture",
            "choices": [
                {
                    "kind": "smooth_random",
                    "weight": 1.0,
                    "modes": [2, 4],
                    "amplitude": [0.1, 0.2],
                    "mean": [-0.05, 0.05],
                },
                {
                    "kind": "random_fourier",
                    "weight": 1.0,
                    "min_mode": 2,
                    "max_mode": 6,
                    "amplitude": [0.1, 0.2],
                    "mean": [-0.05, 0.05],
                    "spectral_decay": 1.0,
                },
                {
                    "kind": "localized_bump",
                    "weight": 1.0,
                    "n_bumps": [2, 4],
                    "amplitude": [0.1, 0.2],
                    "mean": [-0.05, 0.05],
                    "width_min": 0.03,
                    "width_max": 0.08,
                },
            ],
        },
        splits={"train": 0.5, "val": 0.25, "test": 0.25},
    )

    dataset = generate_trajectory_dataset(config)

    assert dataset.trajectories.shape == (8, 3, 32)
    assert np.isfinite(dataset.trajectories).all()

    trajectory_metadata = dataset.metadata["trajectory_metadata"]
    assert len(trajectory_metadata) == 8

    kinds = [item["initial_condition"]["kind"] for item in trajectory_metadata]

    assert set(kinds).issubset({"smooth_random", "random_fourier", "localized_bump"})

    for item in trajectory_metadata:
        params = item["initial_condition"]["parameters"]
        assert "mixture_choice_index" in params
        assert "mixture_child_seed" in params


def test_mixture_data_generation_is_deterministic() -> None:
    config = DataGenerationConfig(
        equation="allen_cahn",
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
            "kind": "mixture",
            "choices": [
                {
                    "kind": "small_random_perturbation",
                    "weight": 1.0,
                    "base": [-0.05, 0.05],
                    "amplitude": [0.01, 0.02],
                },
                {
                    "kind": "random_fourier",
                    "weight": 1.0,
                    "min_mode": 2,
                    "max_mode": 6,
                    "amplitude": [0.01, 0.03],
                    "mean": [-0.05, 0.05],
                    "spectral_decay": 2.0,
                },
            ],
        },
        splits={
            "train": 0.5,
            "val": 0.25,
            "test": 0.25,
        },
    )

    dataset_1 = generate_trajectory_dataset(config)
    dataset_2 = generate_trajectory_dataset(config)

    np.testing.assert_allclose(dataset_1.trajectories, dataset_2.trajectories)
    np.testing.assert_allclose(dataset_1.epsilons, dataset_2.epsilons)
    np.testing.assert_array_equal(dataset_1.seeds, dataset_2.seeds)
    assert (
        dataset_1.metadata["trajectory_metadata"]
        == dataset_2.metadata["trajectory_metadata"]
    )


def test_summarize_dataset_includes_ic_kind_counts() -> None:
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
            "kind": "random_fourier",
            "min_mode": 2,
            "max_mode": 6,
            "amplitude": 0.1,
            "mean": 0.0,
            "spectral_decay": 1.0,
        },
        splits={
            "train": 0.5,
            "val": 0.25,
            "test": 0.25,
        },
    )

    dataset = generate_trajectory_dataset(config)
    summary = summarize_dataset(dataset)

    assert summary["ic_kind_counts"] == {"random_fourier": 4}


def test_make_initial_condition_wrapper_returns_array() -> None:
    from phaseops.grids import PeriodicGrid1D

    grid = PeriodicGrid1D(n=32, length=1.0)

    u0 = make_initial_condition(
        grid=grid,
        equation="allen_cahn",
        epsilon=0.05,
        config={
            "kind": "random_fourier",
            "min_mode": 2,
            "max_mode": 6,
            "amplitude": 0.1,
            "mean": 0.0,
            "spectral_decay": 1.0,
        },
        seed=123,
    )

    sample = sample_initial_condition(
        grid=grid,
        equation="allen_cahn",
        epsilon=0.05,
        config={
            "kind": "random_fourier",
            "min_mode": 2,
            "max_mode": 6,
            "amplitude": 0.1,
            "mean": 0.0,
            "spectral_decay": 1.0,
        },
        seed=123,
    )

    assert u0.shape == (grid.n,)
    np.testing.assert_allclose(u0, sample.values)
    assert sample.kind == "random_fourier"


def test_ordered_fourier_modes_handle_overlapping_ranges() -> None:
    grid = PeriodicGrid1D(
        n=128,
        length=1.0,
    )

    config = {
        "kind": "random_fourier",
        "min_mode": [1, 16],
        "max_mode": [8, 36],
        "enforce_min_le_max": True,
        "amplitude": [0.15, 0.70],
        "mean": [-0.20, 0.20],
        "spectral_decay": [0.2, 2.0],
    }

    for seed in range(200):
        sample = sample_initial_condition(
            grid=grid,
            equation="allen_cahn",
            epsilon=0.05,
            config=config,
            seed=seed,
        )

        parameters = sample.parameters

        assert parameters["min_mode"] <= parameters["max_mode"]

        assert 1 <= parameters["min_mode"] <= 16
        assert 8 <= parameters["max_mode"] <= 36
        assert np.isfinite(sample.values).all()


def test_ordered_fourier_sampling_preserves_safe_config_behavior() -> None:
    grid = PeriodicGrid1D(
        n=128,
        length=1.0,
    )

    original_config = {
        "kind": "random_fourier",
        "min_mode": [1, 4],
        "max_mode": [8, 18],
        "amplitude": [0.15, 0.70],
        "mean": [-0.20, 0.20],
        "spectral_decay": [0.8, 2.0],
    }

    ordered_config = {
        **original_config,
        "enforce_min_le_max": True,
    }

    for seed in range(50):
        original = sample_initial_condition(
            grid=grid,
            equation="allen_cahn",
            epsilon=0.05,
            config=original_config,
            seed=seed,
        )

        ordered = sample_initial_condition(
            grid=grid,
            equation="allen_cahn",
            epsilon=0.05,
            config=ordered_config,
            seed=seed,
        )

        np.testing.assert_array_equal(
            original.values,
            ordered.values,
        )

        assert original.parameters == ordered.parameters


def test_ordered_fourier_sampling_rejects_impossible_range() -> None:
    grid = PeriodicGrid1D(
        n=128,
        length=1.0,
    )

    config = {
        "kind": "random_fourier",
        "min_mode": 20,
        "max_mode": [8, 18],
        "enforce_min_le_max": True,
        "amplitude": 0.5,
        "mean": 0.0,
        "spectral_decay": 1.0,
    }

    with pytest.raises(
        ValueError,
        match="cannot satisfy",
    ):
        sample_initial_condition(
            grid=grid,
            equation="allen_cahn",
            epsilon=0.05,
            config=config,
            seed=123,
        )


def test_random_fourier_exclusion_domain_is_respected() -> None:
    grid = PeriodicGrid1D(
        n=128,
        length=1.0,
    )

    config = {
        "kind": "random_fourier",
        "shell_name": "a1",
        "min_mode": [1, 6],
        "max_mode": [8, 22],
        "enforce_min_le_max": True,
        "amplitude": [0.15, 0.70],
        "mean": [-0.20, 0.20],
        "spectral_decay": [0.6, 2.0],
        "exclude_domain": {
            "min_mode": [1, 4],
            "max_mode": [8, 18],
            "spectral_decay": [0.8, 2.0],
        },
    }

    for seed in range(200):
        sample = sample_initial_condition(
            grid=grid,
            equation="allen_cahn",
            epsilon=0.05,
            config=config,
            seed=seed,
        )

        parameters = sample.parameters

        inside_excluded_domain = (
            1 <= parameters["min_mode"] <= 4
            and 8 <= parameters["max_mode"] <= 18
            and 0.8 <= parameters["spectral_decay"] <= 2.0
        )

        assert not inside_excluded_domain
        assert parameters["shell_name"] == "a1"
        assert parameters["sampling_attempts"] >= 1
        assert np.isfinite(sample.values).all()


def test_random_fourier_exclusion_sampling_is_deterministic() -> None:
    grid = PeriodicGrid1D(
        n=128,
        length=1.0,
    )

    config = {
        "kind": "random_fourier",
        "shell_name": "a2",
        "min_mode": [1, 10],
        "max_mode": [8, 30],
        "enforce_min_le_max": True,
        "amplitude": [0.15, 0.70],
        "mean": [-0.20, 0.20],
        "spectral_decay": [0.4, 2.0],
        "exclude_domain": {
            "min_mode": [1, 6],
            "max_mode": [8, 22],
            "spectral_decay": [0.6, 2.0],
        },
    }

    first = sample_initial_condition(
        grid=grid,
        equation="allen_cahn",
        epsilon=0.05,
        config=config,
        seed=123,
    )

    second = sample_initial_condition(
        grid=grid,
        equation="allen_cahn",
        epsilon=0.05,
        config=config,
        seed=123,
    )

    np.testing.assert_array_equal(
        first.values,
        second.values,
    )

    assert first.parameters == second.parameters


def test_random_fourier_impossible_exclusion_raises() -> None:
    grid = PeriodicGrid1D(
        n=128,
        length=1.0,
    )

    config = {
        "kind": "random_fourier",
        "min_mode": [1, 4],
        "max_mode": [8, 18],
        "enforce_min_le_max": True,
        "amplitude": [0.15, 0.70],
        "mean": [-0.20, 0.20],
        "spectral_decay": [0.8, 2.0],
        "exclude_domain": {
            "min_mode": [1, 4],
            "max_mode": [8, 18],
            "spectral_decay": [0.8, 2.0],
        },
        "max_sampling_attempts": 20,
    }

    with pytest.raises(
        ValueError,
        match="Unable to sample",
    ):
        sample_initial_condition(
            grid=grid,
            equation="allen_cahn",
            epsilon=0.05,
            config=config,
            seed=123,
        )
