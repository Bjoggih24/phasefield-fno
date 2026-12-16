"""Tests for checkpoint loading and rollout utilities."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from phaseops.data.datasets import OneStepDatasetConfig
from phaseops.data.generate import DataGenerationConfig, generate_trajectory_dataset
from phaseops.metrics.errors import (
    relative_l2_error_over_time,
    summarize_rollout_errors,
)
from phaseops.models.fno1d import FNO1D, FNO1DConfig
from phaseops.training.checkpoints import load_fno_checkpoint
from phaseops.training.rollout import (
    rollout_fno,
    rollout_on_trajectory,
    select_trajectory_indices,
)
from scripts.evaluate_fno_rollout import RolloutEvaluationConfig


def test_plot_limit_defaults_to_example_count_and_respects_zero() -> None:
    options = dict(dataset_path="data.npz", checkpoint_path="net.pt", output_dir="out")
    assert RolloutEvaluationConfig.from_dict(options).max_plots == 3
    selected = {**options, "n_examples": 7}
    assert RolloutEvaluationConfig.from_dict(selected).max_plots == 7
    disabled = RolloutEvaluationConfig.from_dict({**selected, "max_plots": 0})
    assert disabled.max_plots == 0


class ZeroOneStepModel(nn.Module):
    """Model that always predicts zero one-step output."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(x.shape[0], x.shape[1], 1, device=x.device, dtype=x.dtype)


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


def test_rollout_rejects_broadcastable_single_point_update() -> None:
    class SinglePoint(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x[:, :1, :1]

    with pytest.raises(ValueError, match="model output shape"):
        rollout_on_trajectory(
            model=SinglePoint(),
            dataset=_make_tiny_dataset(),
            trajectory_index=0,
            config=OneStepDatasetConfig(),
            device=torch.device("cpu"),
            prediction_mode="residual",
        )


def test_rollout_rejects_nonfinite_prediction_before_feedback() -> None:
    class InvalidField(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full_like(x[..., :1], float("nan"))

    with pytest.raises(ValueError, match="Non-finite.*step 1"):
        rollout_on_trajectory(
            model=InvalidField(),
            dataset=_make_tiny_dataset(),
            trajectory_index=0,
            config=OneStepDatasetConfig(),
            device=torch.device("cpu"),
        )


def test_rollout_rejects_nonfinite_initial_state() -> None:
    dataset = _make_tiny_dataset()
    dataset.trajectories[0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="Non-finite.*step 0"):
        rollout_on_trajectory(
            model=ZeroOneStepModel(),
            dataset=dataset,
            trajectory_index=0,
            config=OneStepDatasetConfig(),
            device=torch.device("cpu"),
        )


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


def test_residual_rollout_with_zero_model_preserves_initial_state() -> None:
    dataset = _make_tiny_dataset()
    initial_state = dataset.trajectories[0, 0]

    prediction = rollout_fno(
        model=ZeroOneStepModel(),
        initial_state=initial_state,
        x=dataset.x,
        epsilon=float(dataset.epsilons[0]),
        mobility=float(dataset.mobilities[0]),
        n_steps=dataset.n_saved - 1,
        config=OneStepDatasetConfig(),
        device=torch.device("cpu"),
        prediction_mode="residual",
    )

    assert prediction.shape == dataset.trajectories[0].shape

    expected = torch.as_tensor(initial_state).repeat(dataset.n_saved, 1).numpy()
    torch.testing.assert_close(
        torch.as_tensor(prediction),
        torch.as_tensor(expected),
    )


def test_direct_rollout_with_zero_model_goes_to_zero_after_first_step() -> None:
    dataset = _make_tiny_dataset()
    initial_state = dataset.trajectories[0, 0]

    prediction = rollout_fno(
        model=ZeroOneStepModel(),
        initial_state=initial_state,
        x=dataset.x,
        epsilon=float(dataset.epsilons[0]),
        mobility=float(dataset.mobilities[0]),
        n_steps=dataset.n_saved - 1,
        config=OneStepDatasetConfig(),
        device=torch.device("cpu"),
        prediction_mode="direct",
    )

    assert prediction.shape == dataset.trajectories[0].shape
    torch.testing.assert_close(
        torch.as_tensor(prediction[0]),
        torch.as_tensor(initial_state),
    )
    torch.testing.assert_close(
        torch.as_tensor(prediction[1:]),
        torch.zeros_like(torch.as_tensor(prediction[1:])),
    )


def test_mass_projected_rollout_preserves_initial_mean() -> None:
    dataset = _make_tiny_dataset()
    initial_state = dataset.trajectories[0, 0]
    initial_mean = float(initial_state.mean())

    prediction = rollout_fno(
        model=ZeroOneStepModel(),
        initial_state=initial_state,
        x=dataset.x,
        epsilon=float(dataset.epsilons[0]),
        mobility=float(dataset.mobilities[0]),
        n_steps=dataset.n_saved - 1,
        config=OneStepDatasetConfig(),
        device=torch.device("cpu"),
        prediction_mode="direct",
        mass_projection=True,
    )

    predicted_means = torch.as_tensor(prediction.mean(axis=1))
    expected_means = torch.full_like(predicted_means, initial_mean)

    torch.testing.assert_close(predicted_means, expected_means)
