"""Supervised losses and error metrics for neural operator training."""

from __future__ import annotations

from typing import TypeAlias

import torch
import torch.nn.functional as F

Tensor: TypeAlias = torch.Tensor


def mse_loss(prediction: Tensor, target: Tensor) -> Tensor:
    """Return mean square error loss."""
    return F.mse_loss(prediction, target)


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
