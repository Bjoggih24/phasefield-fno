"""Initial condition generators for one-dimensional phase-field PDEs."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from phaseops.grids import PeriodicGrid1D

Array: TypeAlias = NDArray[np.float64]


def _make_rng(seed: int | None = None) -> np.random.Generator:
    """Create a NumPy random generator."""
    return np.random.default_rng(seed)


def smooth_random_field(
    grid: PeriodicGrid1D,
    *,
    modes: int = 8,
    amplitude: float = 0.5,
    mean: float = 0.0,
    seed: int | None = None,
) -> Array:
    """
    Generate a smooth random periodic field.

    The field is built from a finite Fourier series with coefficients that
    decay like ``1 / m^2``. This gives smooth random initial conditions that
    are useful for PDE trajectory generation.

    Parameters
    ----------
    grid:
        Periodic spatial grid.
    modes:
        Number of Fourier modes used.
    amplitude:
        Maximum absolute deviation from ``mean`` after normalization.
    mean:
        Mean value around which the random field fluctuates.
    seed:
        Optional random seed.

    Returns
    -------
    np.ndarray
        Field with shape ``(grid.n,)``.
    """
    if modes <= 0:
        raise ValueError("modes must be positive.")
    if amplitude < 0:
        raise ValueError("amplitude must be non-negative.")

    rng = _make_rng(seed)
    x = grid.x

    max_mode = min(modes, grid.n // 2 - 1)
    if max_mode <= 0:
        raise ValueError("grid.n is too small for random Fourier initial conditions.")

    field = np.zeros(grid.n, dtype=np.float64)

    for mode in range(1, max_mode + 1):
        omega_x = 2.0 * np.pi * mode * x / grid.length
        scale = 1.0 / mode**2

        a = rng.normal(loc=0.0, scale=scale)
        b = rng.normal(loc=0.0, scale=scale)

        field += a * np.cos(omega_x) + b * np.sin(omega_x)

    field -= float(np.mean(field))

    max_abs = float(np.max(np.abs(field)))
    if max_abs > 0.0:
        field = amplitude * field / max_abs

    return (mean + field).astype(np.float64)


def tanh_interface_pair(
    grid: PeriodicGrid1D,
    *,
    epsilon: float,
    left: float = 0.25,
    right: float = 0.75,
) -> Array:
    """
    Generate an approximate two-interface profile.

    This creates a field that is approximately ``+1`` between ``left`` and
    ``right`` and approximately ``-1`` outside that interval.

    Notes
    -----
    This is not a mathematically exact periodic stationary solution. It is a
    convenient smooth interface-like initial condition.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")
    if not 0.0 <= left < right <= grid.length:
        raise ValueError("Require 0 <= left < right <= grid.length.")

    x = grid.x
    width = np.sqrt(2.0) * epsilon

    left_layer = np.tanh((x - left) / width)
    right_layer = np.tanh((x - right) / width)

    return (left_layer - right_layer - 1.0).astype(np.float64)


def small_random_perturbation(
    grid: PeriodicGrid1D,
    *,
    base: float = 0.0,
    amplitude: float = 0.01,
    seed: int | None = None,
) -> Array:
    """
    Generate a small uniform random perturbation around a base value.

    This is especially useful for Cahn--Hilliard spinodal decomposition
    experiments, where one often starts near a homogeneous state.
    """
    if amplitude < 0:
        raise ValueError("amplitude must be non-negative.")

    rng = _make_rng(seed)
    noise = rng.uniform(low=-amplitude, high=amplitude, size=grid.n)

    return (base + noise).astype(np.float64)
