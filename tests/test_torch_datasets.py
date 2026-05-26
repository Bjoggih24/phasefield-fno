"""Tests for PyTorch one-step datasets."""

from __future__ import annotations

import numpy as np
import torch

from phaseops.data.datasets import (
    OneStepDatasetConfig,
    OneStepPairDataset,
    make_dataloaders,
    make_one_step_datasets,
)
from phaseops.data.generate import DataGenerationConfig, generate_trajectory_dataset


def _make_tiny_dataset():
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

    return generate_trajectory_dataset(config)


def test_one_step_pair_dataset_lengths() -> None:
    dataset = _make_tiny_dataset()
    pair_config = OneStepDatasetConfig()

    train, val, test = make_one_step_datasets(dataset, config=pair_config)

    # n_saved = 3, so each trajectory gives 2 one-step pairs
    assert len(train) == 2 * 2
    assert len(val) == 1 * 2
    assert len(test) == 1 * 2


def test_one_step_pair_shapes_and_channels() -> None:
    dataset = _make_tiny_dataset()
    pair_config = OneStepDatasetConfig(
        include_x=True,
        include_epsilon=True,
        include_mobility=False,
    )

    train = OneStepPairDataset(dataset, split="train", config=pair_config)

    inputs, targets = train[0]

    assert inputs.shape == (dataset.n_grid, 3)
    assert targets.shape == (dataset.n_grid, 1)

    assert inputs.dtype == torch.float32
    assert targets.dtype == torch.float32
    assert train.n_channels == 3


def test_one_step_pair_values_match_underlying_trajectory() -> None:
    dataset = _make_tiny_dataset()
    pair_config = OneStepDatasetConfig(
        include_x=True,
        include_epsilon=True,
        include_mobility=False,
        dtype=torch.float64,
    )

    train = OneStepPairDataset(dataset, split="train", config=pair_config)

    trajectory_index, time_index = train.pair_metadata(0)
    inputs, targets = train[0]

    expected_u = dataset.trajectories[trajectory_index, time_index]
    expected_target = dataset.trajectories[trajectory_index, time_index + 1]
    expected_x = dataset.x
    expected_epsilon = dataset.epsilons[trajectory_index]

    np.testing.assert_allclose(inputs[:, 0].numpy(), expected_u)
    np.testing.assert_allclose(inputs[:, 1].numpy(), expected_x)
    np.testing.assert_allclose(inputs[:, 2].numpy(), expected_epsilon)
    np.testing.assert_allclose(targets[:, 0].numpy(), expected_target)


def test_one_step_pair_can_include_mobility_channel() -> None:
    dataset = _make_tiny_dataset()
    pair_config = OneStepDatasetConfig(
        include_x=True,
        include_epsilon=True,
        include_mobility=True,
    )

    train = OneStepPairDataset(dataset, split="train", config=pair_config)
    inputs, targets = train[0]

    assert inputs.shape == (dataset.n_grid, 4)
    assert targets.shape == (dataset.n_grid, 1)
    assert train.n_channels == 4


def test_dataloaders_return_batched_tensors() -> None:
    dataset = _make_tiny_dataset()
    pair_config = OneStepDatasetConfig()

    train_loader, val_loader, test_loader = make_dataloaders(
        dataset,
        batch_size=2,
        config=pair_config,
        shuffle_train=False,
    )

    inputs, targets = next(iter(train_loader))

    assert inputs.shape == (2, dataset.n_grid, 3)
    assert targets.shape == (2, dataset.n_grid, 1)

    assert len(val_loader.dataset) == 2
    assert len(test_loader.dataset) == 2
