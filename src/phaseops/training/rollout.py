"""Autoregressive rollout utilities for trained one-step FNO models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from phaseops.data.datasets import OneStepDatasetConfig, SplitName
from phaseops.data.generate import TrajectoryDataset
from phaseops.data.model_inputs import ModelInputSpec, build_torch_model_inputs
from phaseops.training.supervised import PredictionMode, validate_prediction_mode

Array: TypeAlias = NDArray[np.float64]
Tensor: TypeAlias = torch.Tensor


@dataclass(frozen=True)
class RolloutResult:
    """Container for one model rollout against one reference trajectory."""

    equation: str
    trajectory_index: int
    reference: Array
    prediction: Array
    x: Array
    t: Array
    epsilon: float
    mobility: float


def select_trajectory_indices(
    dataset: TrajectoryDataset,
    *,
    split: SplitName,
) -> NDArray[np.int64]:
    """Return trajectory indices for a split."""
    if split == "train":
        return dataset.splits.train
    if split == "val":
        return dataset.splits.val
    if split == "test":
        return dataset.splits.test
    if split == "all":
        return np.arange(dataset.n_trajectories, dtype=np.int64)

    raise ValueError(f"Unknown split {split!r}.")


def project_to_initial_mean(
    u: NDArray[np.floating],
    *,
    initial_mean: float,
) -> Array:
    """
    Project a state to have the prescribed spatial mean.

    This is used as a simple mass-conservation correction for
    Cahn--Hilliard rollouts.
    """
    u_arr = np.asarray(u, dtype=np.float64)

    if u_arr.ndim != 1:
        raise ValueError("u must have shape (n_grid,).")

    return u_arr - float(np.mean(u_arr)) + float(initial_mean)


def project_to_zero_mean(
    u: NDArray[np.floating],
) -> Array:
    """
    Project a one-dimensional update to have zero spatial mean.

    This is used by mean-free residual rollouts for Cahn--Hilliard.
    """
    u_arr = np.asarray(u, dtype=np.float64)

    if u_arr.ndim != 1:
        raise ValueError("u must have shape (n_grid,).")

    return u_arr - float(np.mean(u_arr))


def make_single_step_input(
    *,
    u: NDArray[np.floating],
    x: NDArray[np.floating],
    epsilon: float,
    mobility: float,
    config: OneStepDatasetConfig,
    device: torch.device,
) -> Tensor:
    """
    Create one model input from a current state.

    Return tensor with shape ``(1, n_grid, n_channels)``.
    """
    u_arr = np.asarray(u, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)

    if u_arr.ndim != 1:
        raise ValueError("u must have shape (n_grid,).")
    if x_arr.shape != u_arr.shape:
        raise ValueError("x and u must have matching shapes.")

    input_tensor = build_torch_model_inputs(
        u=torch.as_tensor(u_arr, dtype=config.dtype, device=device),
        x=torch.as_tensor(x_arr, dtype=config.dtype, device=device),
        epsilon=epsilon,
        mobility=mobility,
        spec=ModelInputSpec(
            include_x=config.include_x,
            include_epsilon=config.include_epsilon,
            include_mobility=config.include_mobility,
        ),
    )
    return input_tensor.unsqueeze(0)


@torch.no_grad()
def rollout_fno(
    *,
    model: nn.Module,
    initial_state: NDArray[np.floating],
    x: NDArray[np.floating],
    epsilon: float,
    mobility: float,
    n_steps: int,
    config: OneStepDatasetConfig,
    device: torch.device,
    prediction_mode: PredictionMode = "direct",
    mass_projection: bool = False,
) -> Array:
    """
    Generate an autoregressive FNO rollout.

    The initial state is copied into the first snapshot. Then the model is
    repeatedly applied to its own prediction.

    If mass_projection is true, each predicted state is projected back to the
    spatial mean of the initial state. This is intended for Cahn--Hilliard
    rollouts, where the spatial mean is a conserved quantity.

    If prediction_mode is mean_free_residual, the model output is interpreted
    as a residual update and projected to have zero spatial mean before being
    added to the current state.
    """
    if n_steps <= 0:
        raise ValueError("n_steps must be positive.")

    prediction_mode = validate_prediction_mode(prediction_mode)

    u = np.asarray(initial_state, dtype=np.float64).copy()

    if u.ndim != 1:
        raise ValueError("initial_state must have shape (n_grid,).")
    if not np.isfinite(u).all():
        raise ValueError("Non-finite initial state at step 0.")

    prediction = np.empty((n_steps + 1, u.size), dtype=np.float64)
    prediction[0] = u

    initial_mean = float(np.mean(u))

    model.eval()

    for step in range(1, n_steps + 1):
        model_input = make_single_step_input(
            u=u,
            x=x,
            epsilon=epsilon,
            mobility=mobility,
            config=config,
            device=device,
        )

        model_output = model(model_input)

        if model_output.shape != (1, u.size, 1):
            raise ValueError(
                f"Expected model output shape (1, {u.size}, 1), got "
                f"{tuple(model_output.shape)}."
            )

        raw_output = (
            model_output.squeeze(0)
            .squeeze(-1)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        if prediction_mode == "direct":
            u = raw_output
        elif prediction_mode == "residual":
            u = u + raw_output
        elif prediction_mode == "mean_free_residual":
            u = u + project_to_zero_mean(raw_output)
        else:
            raise ValueError(f"Unknown prediction_mode {prediction_mode!r}.")

        if mass_projection:
            u = project_to_initial_mean(u, initial_mean=initial_mean)

        if not np.isfinite(u).all():
            raise ValueError(f"Non-finite rollout state at step {step}.")
        prediction[step] = u

    return prediction


def rollout_on_trajectory(
    *,
    model: nn.Module,
    dataset: TrajectoryDataset,
    trajectory_index: int,
    config: OneStepDatasetConfig,
    device: torch.device,
    prediction_mode: PredictionMode = "direct",
    mass_projection: bool = False,
) -> RolloutResult:
    """Roll out a model on one trajectory from a dataset."""
    if not 0 <= trajectory_index < dataset.n_trajectories:
        raise IndexError("trajectory_index out of range.")

    reference = dataset.trajectories[trajectory_index]
    n_steps = dataset.n_saved - 1

    epsilon = float(dataset.epsilons[trajectory_index])
    mobility = float(dataset.mobilities[trajectory_index])

    prediction = rollout_fno(
        model=model,
        initial_state=reference[0],
        x=dataset.x,
        epsilon=epsilon,
        mobility=mobility,
        n_steps=n_steps,
        config=config,
        device=device,
        prediction_mode=prediction_mode,
        mass_projection=mass_projection,
    )

    return RolloutResult(
        equation=dataset.equation,
        trajectory_index=trajectory_index,
        reference=reference,
        prediction=prediction,
        x=dataset.x,
        t=dataset.t,
        epsilon=epsilon,
        mobility=mobility,
    )
