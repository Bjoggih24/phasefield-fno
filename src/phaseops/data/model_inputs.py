"""Authoritative model-input channel construction for one-dimensional fields."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray


@dataclass(frozen=True)
class ModelInputSpec:
    """Select channels in fixed ``u, x, epsilon, mobility`` order."""

    include_x: bool = True
    include_epsilon: bool = True
    include_mobility: bool = False

    @property
    def channel_names(self) -> tuple[str, ...]:
        names = ["u"]
        if self.include_x:
            names.append("x")
        if self.include_epsilon:
            names.append("epsilon")
        if self.include_mobility:
            names.append("mobility")
        return tuple(names)


def _numpy_parameter(
    value: float | NDArray[np.floating],
    *,
    n_samples: int,
    name: str,
) -> NDArray[np.float64]:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        return np.full(n_samples, float(array), dtype=np.float64)
    if array.shape != (n_samples,):
        raise ValueError(f"{name} must be scalar or have shape (n_samples,).")
    return array


def build_numpy_model_inputs(
    *,
    u: NDArray[np.floating],
    x: NDArray[np.floating],
    epsilon: float | NDArray[np.floating],
    mobility: float | NDArray[np.floating],
    spec: ModelInputSpec,
) -> NDArray[np.float64]:
    """Build NumPy inputs, preserving a one- or two-dimensional state batch shape."""
    state = np.asarray(u, dtype=np.float64)
    coordinate = np.asarray(x, dtype=np.float64)
    if state.ndim not in {1, 2}:
        raise ValueError("u must have shape (n_grid,) or (n_samples, n_grid).")

    batched = state.ndim == 2
    states = state if batched else state[None, :]
    n_samples, n_grid = states.shape
    if coordinate.shape != (n_grid,):
        raise ValueError("x must have shape (n_grid,).")

    epsilons = _numpy_parameter(epsilon, n_samples=n_samples, name="epsilon")
    mobilities = _numpy_parameter(mobility, n_samples=n_samples, name="mobility")
    channels = [states[:, :, None]]
    if spec.include_x:
        channels.append(
            np.broadcast_to(coordinate[None, :, None], (n_samples, n_grid, 1))
        )
    if spec.include_epsilon:
        channels.append(
            np.broadcast_to(epsilons[:, None, None], (n_samples, n_grid, 1))
        )
    if spec.include_mobility:
        channels.append(
            np.broadcast_to(mobilities[:, None, None], (n_samples, n_grid, 1))
        )

    result = np.concatenate(channels, axis=-1).astype(np.float64)
    return result if batched else result[0]


def _torch_parameter(
    value: float | torch.Tensor,
    *,
    states: torch.Tensor,
    n_samples: int,
    name: str,
) -> torch.Tensor:
    parameter = torch.as_tensor(value, dtype=states.dtype, device=states.device)
    if parameter.ndim == 0:
        return parameter.expand(n_samples)
    if tuple(parameter.shape) != (n_samples,):
        raise ValueError(f"{name} must be scalar or have shape (n_samples,).")
    return parameter


def build_torch_model_inputs(
    *,
    u: torch.Tensor,
    x: torch.Tensor,
    epsilon: float | torch.Tensor,
    mobility: float | torch.Tensor,
    spec: ModelInputSpec,
) -> torch.Tensor:
    """Build Torch inputs without changing the state tensor's dtype or device."""
    if u.ndim not in {1, 2}:
        raise ValueError("u must have shape (n_grid,) or (n_samples, n_grid).")
    if x.device != u.device:
        raise ValueError("x and u must be on the same device.")
    if x.dtype != u.dtype:
        raise ValueError("x and u must have the same dtype.")

    batched = u.ndim == 2
    states = u if batched else u.unsqueeze(0)
    n_samples, n_grid = states.shape
    if tuple(x.shape) != (n_grid,):
        raise ValueError("x must have shape (n_grid,).")

    epsilons = _torch_parameter(
        epsilon, states=states, n_samples=n_samples, name="epsilon"
    )
    mobilities = _torch_parameter(
        mobility, states=states, n_samples=n_samples, name="mobility"
    )
    channels = [states.unsqueeze(-1)]
    if spec.include_x:
        channels.append(x.view(1, n_grid, 1).expand(n_samples, n_grid, 1))
    if spec.include_epsilon:
        channels.append(epsilons.view(n_samples, 1, 1).expand(n_samples, n_grid, 1))
    if spec.include_mobility:
        channels.append(mobilities.view(n_samples, 1, 1).expand(n_samples, n_grid, 1))

    result = torch.cat(channels, dim=-1)
    return result if batched else result[0]
