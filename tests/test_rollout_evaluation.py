"""Tests for checkpoint loading and rollout utilities."""

from __future__ import annotations

import torch

from phaseops.data.datasets import OneStepDatasetConfig
from phaseops.data.generate import DataGenerationConfig, generate_trajectory_dataset
from phaseops.metrics.errors import (
    relative_l2_error_over_time,
    summarize_rollout_errors,
)
from phaseops.models.fno1d import FNO1D, FNO1DConfig
from phaseops.training.checkpoints import load_fno_checkpoint
from phaseops.training.rollout import rollout_on_trajectory, select_trajectory_indices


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


def test_select_trajectory_indices() -> None:
    dataset = _make_tiny_dataset()

    assert select_trajectory_indices(dataset, split="train").size == 2
    assert select_trajectory_indices(dataset, split="val").size == 1
    assert select_trajectory_indices(dataset, split="test").size == 1
    assert select_trajectory_indices(dataset, split="all").size == 4


def test_rollout_on_trajectory_shapes() -> None:
    dataset = _make_tiny_dataset()

    model = FNO1D(
        FNO1DConfig(
            in_channels=3,
            out_channels=1,
            modes=8,
            width=8,
            n_layers=2,
            projection_hidden_channels=16,
        )
    )

    result = rollout_on_trajectory(
        model=model,
        dataset=dataset,
        trajectory_index=0,
        config=OneStepDatasetConfig(),
        device=torch.device("cpu"),
    )

    assert result.reference.shape == dataset.trajectories[0].shape
    assert result.prediction.shape == dataset.trajectories[0].shape
    assert result.x.shape == dataset.x.shape
    assert result.t.shape == dataset.t.shape


def test_rollout_error_summary() -> None:
    dataset = _make_tiny_dataset()
    reference = dataset.trajectories[0]
    prediction = reference.copy()

    rel_l2 = relative_l2_error_over_time(prediction, reference)
    summary = summarize_rollout_errors(prediction, reference)

    assert rel_l2.shape == (dataset.n_saved,)
    assert summary["relative_l2_final"] == 0.0
    assert summary["mse_final"] == 0.0


def test_load_fno_checkpoint_roundtrip(tmp_path) -> None:
    model_config = FNO1DConfig(
        in_channels=3,
        out_channels=1,
        modes=8,
        width=8,
        n_layers=2,
        projection_hidden_channels=16,
    )
    model = FNO1D(model_config)

    checkpoint_path = tmp_path / "model.pt"

    torch.save(
        {
            "epoch": 1,
            "metrics": {"loss": 1.0},
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": {},
            "model_config": {
                "in_channels": 3,
                "out_channels": 1,
                "modes": 8,
                "width": 8,
                "n_layers": 2,
                "projection_hidden_channels": 16,
                "activation": "gelu",
            },
            "training_config": {},
        },
        checkpoint_path,
    )

    loaded_model, checkpoint = load_fno_checkpoint(
        checkpoint_path,
        device=torch.device("cpu"),
    )

    assert isinstance(loaded_model, FNO1D)
    assert checkpoint["epoch"] == 1
