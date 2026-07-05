"""Tests for short-rollout datasets."""

from __future__ import annotations

import torch

from phaseops.data.generate import DataGenerationConfig, generate_trajectory_dataset
from phaseops.data.rollout_datasets import (
    ShortRolloutDataset,
    ShortRolloutDatasetConfig,
)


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


def test_short_rollout_dataset_shapes() -> None:
    dataset = _make_tiny_dataset()

    rollout_dataset = ShortRolloutDataset(
        dataset,
        split="train",
        config=ShortRolloutDatasetConfig(
            rollout_steps=2,
            include_x=True,
            include_epsilon=True,
            include_mobility=False,
        ),
    )

    inputs, targets = rollout_dataset[0]

    assert inputs.shape == (32, 3)
    assert targets.shape == (2, 32, 1)
    assert inputs.dtype == torch.float32
    assert targets.dtype == torch.float32


def test_short_rollout_dataset_length() -> None:
    dataset = _make_tiny_dataset()

    rollout_steps = 2
    rollout_dataset = ShortRolloutDataset(
        dataset,
        split="train",
        config=ShortRolloutDatasetConfig(rollout_steps=rollout_steps),
    )

    expected = dataset.splits.train.size * (dataset.n_saved - rollout_steps)

    assert len(rollout_dataset) == expected


def test_short_rollout_dataset_rejects_too_many_steps() -> None:
    dataset = _make_tiny_dataset()

    try:
        ShortRolloutDataset(
            dataset,
            split="train",
            config=ShortRolloutDatasetConfig(rollout_steps=dataset.n_saved),
        )
    except ValueError:
        return

    raise AssertionError("Expected ValueError for too many rollout steps.")
