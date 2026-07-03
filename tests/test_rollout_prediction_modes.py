"""Tests for rollout prediction modes."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from phaseops.data.datasets import OneStepDatasetConfig
from phaseops.training.rollout import project_to_zero_mean, rollout_fno


class FixedNonzeroMeanUpdate(nn.Module):
    """Dummy model returning the same nonzero-mean update every step."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, n_grid, _ = x.shape
        update = torch.arange(n_grid, dtype=x.dtype, device=x.device)
        update = update.view(1, n_grid, 1)
        return update.expand(batch_size, n_grid, 1)


def test_project_to_zero_mean_returns_zero_mean_update() -> None:
    update = np.array([0.0, 1.0, 2.0, 3.0])

    projected = project_to_zero_mean(update)

    np.testing.assert_allclose(np.mean(projected), 0.0, atol=1e-14)


def test_mean_free_residual_rollout_preserves_spatial_mean() -> None:
    model = FixedNonzeroMeanUpdate()
    initial_state = np.array([1.0, 2.0, 4.0, 8.0], dtype=np.float64)
    x = np.linspace(0.0, 1.0, initial_state.size, endpoint=False)

    prediction = rollout_fno(
        model=model,
        initial_state=initial_state,
        x=x,
        epsilon=0.05,
        mobility=1.0,
        n_steps=4,
        config=OneStepDatasetConfig(
            include_x=True,
            include_epsilon=True,
            include_mobility=False,
        ),
        device=torch.device("cpu"),
        prediction_mode="mean_free_residual",
    )

    np.testing.assert_allclose(
        prediction.mean(axis=1),
        initial_state.mean(),
        atol=1e-12,
    )


def test_standard_residual_rollout_does_not_force_spatial_mean() -> None:
    model = FixedNonzeroMeanUpdate()
    initial_state = np.array([1.0, 2.0, 4.0, 8.0], dtype=np.float64)
    x = np.linspace(0.0, 1.0, initial_state.size, endpoint=False)

    prediction = rollout_fno(
        model=model,
        initial_state=initial_state,
        x=x,
        epsilon=0.05,
        mobility=1.0,
        n_steps=1,
        config=OneStepDatasetConfig(
            include_x=True,
            include_epsilon=True,
            include_mobility=False,
        ),
        device=torch.device("cpu"),
        prediction_mode="residual",
    )

    assert not np.isclose(prediction[1].mean(), initial_state.mean())
