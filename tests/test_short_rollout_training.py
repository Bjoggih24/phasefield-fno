"""Tests for short-rollout FNO training utilities."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW

from phaseops.data.generate import DataGenerationConfig, generate_trajectory_dataset
from phaseops.data.rollout_datasets import (
    ShortRolloutDatasetConfig,
    make_short_rollout_dataloaders,
)
from phaseops.models.fno1d import FNO1D, FNO1DConfig
from phaseops.training.short_rollout import (
    evaluate_short_rollout,
    replace_current_state_channel,
    short_rollout_loss,
    train_short_rollout_one_epoch,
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


def test_replace_current_state_channel_preserves_auxiliary_channels() -> None:
    inputs = torch.zeros(2, 4, 3)
    inputs[..., 1] = 1.0
    inputs[..., 2] = 0.05

    next_state = torch.ones(2, 4, 1)

    updated = replace_current_state_channel(inputs, next_state)

    torch.testing.assert_close(updated[..., 0:1], next_state)
    torch.testing.assert_close(updated[..., 1:], inputs[..., 1:])


class ZeroUpdateModel(nn.Module):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.zeros(inputs.shape[0], inputs.shape[1], 1, device=inputs.device)


def test_short_rollout_loss_is_finite() -> None:
    model = ZeroUpdateModel()

    inputs = torch.zeros(2, 8, 3)
    targets = torch.zeros(2, 3, 8, 1)

    losses = short_rollout_loss(
        model=model,
        inputs=inputs,
        targets=targets,
        prediction_mode="residual",
        loss_weights={"data_weight": 1.0},
    )

    assert torch.isfinite(losses["loss"])
    assert torch.isfinite(losses["relative_l2"])


def test_train_and_evaluate_short_rollout_one_epoch_run() -> None:
    dataset = _make_tiny_dataset()

    rollout_config = ShortRolloutDatasetConfig(
        rollout_steps=2,
        include_x=True,
        include_epsilon=True,
        include_mobility=False,
    )

    train_loader, val_loader, _ = make_short_rollout_dataloaders(
        dataset,
        batch_size=2,
        config=rollout_config,
        shuffle_train=False,
    )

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

    optimizer = AdamW(model.parameters(), lr=1e-3)
    device = torch.device("cpu")

    train_metrics = train_short_rollout_one_epoch(
        model=model,
        dataloader=train_loader,
        optimizer=optimizer,
        device=device,
        prediction_mode="residual",
        loss_weights={"data_weight": 1.0},
    )

    val_metrics = evaluate_short_rollout(
        model=model,
        dataloader=val_loader,
        device=device,
        prediction_mode="residual",
        loss_weights={"data_weight": 1.0},
    )

    expected_keys = {
        "loss",
        "data_loss",
        "mass_loss",
        "gradient_loss",
        "pde_loss",
        "relative_l2",
    }

    assert expected_keys <= set(train_metrics)
    assert expected_keys <= set(val_metrics)
    assert np.isfinite(train_metrics["loss"])
    assert np.isfinite(val_metrics["loss"])
