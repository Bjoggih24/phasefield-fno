"""Supervised losses and error metrics for neural operator training."""

from __future__ import annotations

from typing import TypeAlias

import torch
import torch.nn.functional as F

Tensor: TypeAlias = torch.Tensor


def mse_loss(prediction: Tensor, target: Tensor) -> Tensor:
    """Return mean square error loss."""
    return F.mse_loss(prediction, target)


def mass_conservation_loss(
    prediction: Tensor,
    inputs: Tensor,
) -> Tensor:
    """
    Return a batch-averaged one-step mass conservation loss.

    The current state is assumed to be the first input channel. For a uniform
    periodic grid, matching spatial means is equivalent to matching total mass
    up to multiplication by the fixed domain length.

    The loss is

        mean_batch ( mean_x(prediction) - mean_x(current_state) )^2.
    """
    if prediction.ndim != 3:
        raise ValueError("prediction must have shape (batch, n_grid, channels).")
    if inputs.ndim != 3:
        raise ValueError("inputs must have shape (batch, n_grid, channels).")
    if prediction.shape[0] != inputs.shape[0] or prediction.shape[1] != inputs.shape[1]:
        raise ValueError("prediction and inputs must agree on batch and grid size.")
    if prediction.shape[-1] != 1:
        raise ValueError("mass_conservation_loss currently expects one output channel.")
    if inputs.shape[-1] < 1:
        raise ValueError("inputs must contain the current state as first channel.")

    current_state = inputs[..., 0:1]

    prediction_mean = prediction.mean(dim=1)
    current_mean = current_state.mean(dim=1)

    return F.mse_loss(prediction_mean, current_mean)


def periodic_first_difference(field: Tensor) -> Tensor:
    """
    Return periodic first differences along the spatial dimension.

    This is a discrete H1-seminorm-style quantity. We intentionally do not
    divide by dx here; for the fixed-resolution experiments in this project,
    the constant grid-spacing factor can be absorbed into the configured loss
    weight.
    """
    if field.ndim != 3:
        raise ValueError("field must have shape (batch, n_grid, channels).")

    return torch.roll(field, shifts=-1, dims=1) - field


def periodic_gradient_loss(
    prediction: Tensor,
    target: Tensor,
) -> Tensor:
    """
    Return a periodic finite-difference gradient matching loss.

    The loss is

        MSE(D_x prediction, D_x target),

    where D_x is the periodic first-difference operator.
    """
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction and target must have the same shape, got "
            f"{prediction.shape} and {target.shape}."
        )
    if prediction.ndim != 3:
        raise ValueError(
            "prediction and target must have shape (batch, n_grid, channels)."
        )

    prediction_gradient = periodic_first_difference(prediction)
    target_gradient = periodic_first_difference(target)

    return F.mse_loss(prediction_gradient, target_gradient)


def periodic_spectral_second_derivative(
    field: Tensor,
    *,
    grid_length: float,
) -> Tensor:
    """
    Return the periodic spectral second derivative along the spatial dimension.

    The input is expected to have shape (batch, n_grid, 1). For a periodic
    Fourier mode exp(i k x), the second derivative multiplies the Fourier
    coefficient by -k^2.
    """
    if field.ndim != 3:
        raise ValueError("field must have shape (batch, n_grid, channels).")
    if field.shape[-1] != 1:
        raise ValueError("periodic_spectral_second_derivative expects one channel.")
    if grid_length <= 0.0:
        raise ValueError("grid_length must be positive.")

    n_grid = field.shape[1]
    dx = float(grid_length) / float(n_grid)

    values = field.squeeze(-1)
    coeffs = torch.fft.rfft(values, dim=1)

    freqs = torch.fft.rfftfreq(
        n_grid,
        d=dx,
        device=field.device,
    ).to(dtype=field.dtype)
    wavenumbers = 2.0 * torch.pi * freqs

    d2_coeffs = -(wavenumbers[None, :] ** 2) * coeffs
    d2_values = torch.fft.irfft(d2_coeffs, n=n_grid, dim=1)

    return d2_values.unsqueeze(-1)


def allen_cahn_pde_residual_loss(
    *,
    prediction: Tensor,
    inputs: Tensor,
    dt: float,
    grid_length: float,
    mobility: float = 1.0,
    epsilon_channel_index: int = 2,
) -> Tensor:
    """
    Return an Allen--Cahn PDE residual loss.

    The current state u_n is assumed to be the first input channel. The epsilon
    field is assumed to be the channel at epsilon_channel_index. For the current
    project configs this is channel 2 because inputs are [u, x, epsilon].

    The residual is

        r = (prediction - u_n) / dt
            - M * (epsilon^2 * prediction_xx + prediction - prediction^3).

    The loss is MSE(r, 0).
    """
    if prediction.ndim != 3:
        raise ValueError("prediction must have shape (batch, n_grid, channels).")
    if inputs.ndim != 3:
        raise ValueError("inputs must have shape (batch, n_grid, channels).")
    if prediction.shape[0] != inputs.shape[0] or prediction.shape[1] != inputs.shape[1]:
        raise ValueError("prediction and inputs must agree on batch and grid size.")
    if prediction.shape[-1] != 1:
        raise ValueError("Allen--Cahn PDE loss expects one output channel.")
    if inputs.shape[-1] <= epsilon_channel_index:
        raise ValueError(
            "inputs must contain epsilon at the configured epsilon_channel_index."
        )
    if dt <= 0.0:
        raise ValueError("dt must be positive.")
    if mobility <= 0.0:
        raise ValueError("mobility must be positive.")

    current_state = inputs[..., 0:1]
    epsilon = inputs[..., epsilon_channel_index : epsilon_channel_index + 1]

    prediction_xx = periodic_spectral_second_derivative(
        prediction,
        grid_length=grid_length,
    )

    time_derivative = (prediction - current_state) / float(dt)
    rhs = float(mobility) * (epsilon**2 * prediction_xx + prediction - prediction**3)
    residual = time_derivative - rhs

    return F.mse_loss(residual, torch.zeros_like(residual))


def weighted_supervised_loss(
    *,
    prediction: Tensor,
    target: Tensor,
    inputs: Tensor,
    data_weight: float = 1.0,
    mass_weight: float = 0.0,
    gradient_weight: float = 0.0,
    pde_weight: float = 0.0,
    pde_dt: float | None = None,
    grid_length: float | None = None,
    mobility: float = 1.0,
    pde_equation: str = "allen_cahn",
) -> dict[str, Tensor]:
    """
    Return weighted supervised loss and component losses.

    The total loss is

        data_weight * MSE(prediction, target)
        + mass_weight * mass_conservation_loss(prediction, inputs)
        + gradient_weight * periodic_gradient_loss(prediction, target)
        + pde_weight * pde_residual_loss(prediction, inputs).

    The component losses are returned unweighted so training logs remain
    interpretable across different weights.
    """
    if data_weight < 0.0:
        raise ValueError("data_weight must be non-negative.")
    if mass_weight < 0.0:
        raise ValueError("mass_weight must be non-negative.")
    if gradient_weight < 0.0:
        raise ValueError("gradient_weight must be non-negative.")
    if pde_weight < 0.0:
        raise ValueError("pde_weight must be non-negative.")

    data = mse_loss(prediction, target)
    mass = mass_conservation_loss(prediction, inputs)
    gradient = periodic_gradient_loss(prediction, target)

    if pde_weight > 0.0:
        if pde_equation != "allen_cahn":
            raise ValueError(
                "PDE residual loss is currently implemented for " "Allen--Cahn only."
            )
        if pde_dt is None:
            raise ValueError("pde_dt must be provided when pde_weight > 0.")
        if grid_length is None:
            raise ValueError("grid_length must be provided when pde_weight > 0.")

        pde = allen_cahn_pde_residual_loss(
            prediction=prediction,
            inputs=inputs,
            dt=float(pde_dt),
            grid_length=float(grid_length),
            mobility=float(mobility),
        )
    else:
        pde = prediction.new_tensor(0.0)

    total = (
        data_weight * data
        + mass_weight * mass
        + gradient_weight * gradient
        + pde_weight * pde
    )

    return {
        "loss": total,
        "data_loss": data,
        "mass_loss": mass,
        "gradient_loss": gradient,
        "pde_loss": pde,
    }


def relative_l2_error(
    prediction: Tensor,
    target: Tensor,
    *,
    eps: float = 1e-12,
) -> Tensor:
    """
    Return batch-averaged relative L2 error.

    Parameters
    ----------
    prediction:
        Predicted tensor with shape ``(batch, n_grid, channels)``.
    target:
        Target tensor with the same shape.
    eps:
        Small number preventing division by zero.

    Returns
    -------
    torch.Tensor
        Scalar tensor containing the mean relative L2 error over the batch

    Notes
    -----
    For each sample, we compute
        ||prediction - target||_2 / ||target||_2

    over all spatial points and channels, then average over the batch.
    """
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction and target must have the same shape, got "
            f"{prediction.shape} and {target.shape}."
        )

    if prediction.ndim < 2:
        raise ValueError("prediction and target must have at least two dimensions.")

    batch_size = prediction.shape[0]

    prediction_flat = prediction.reshape(batch_size, -1)
    target_flat = target.reshape(batch_size, -1)

    numerator = torch.linalg.vector_norm(prediction_flat - target_flat, dim=1)
    denominator = torch.linalg.vector_norm(target_flat, dim=1).clamp_min(eps)

    return torch.mean(numerator / denominator)
