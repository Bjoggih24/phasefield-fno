"""Energy and mass diagnostics for phase-field equations."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from phaseops.equations.parameters import PhaseFieldParams
from phaseops.grids import PeriodicGrid1D
from phaseops.solvers.spectral import periodic_integral, spectral_gradient_1d

Array: TypeAlias = NDArray[np.float64]


def double_well_potential(u: NDArray[np.floating]) -> Array:
    """
    Return the double-well potential density.

    Here we use:
        W(u) = 1/4 * (u^2 - 1)^2

    Has minima at `u = -1` and `u = 1`.
    """
    arr = np.asarray(u, dtype=np.float64)
    return 0.25 * (arr**2 - 1.0) ** 2


def phase_field_energy_density(
    u: NDArray[np.floating],
    *,
    grid: PeriodicGrid1D,
    params: PhaseFieldParams,
    axis: int = -1,
) -> Array:
    """
    Return the phase-field energy density.

    The energy functional is

        E[u] = ∫ (epsilon^2 / 2) |u_x|^2 + W(u) dx,

    where

        W(u) = 1/4 (u^2 - 1)^2.

    This function returns the pointwise integrand.
    """
    arr = np.asarray(u, dtype=np.float64)
    ux = spectral_gradient_1d(arr, grid=grid, axis=axis)

    gradient_energy = 0.5 * params.epsilon**2 * ux**2
    potential_energy = double_well_potential(arr)

    return gradient_energy + potential_energy


def phase_field_energy(
    u: NDArray[np.floating],
    *,
    grid: PeriodicGrid1D,
    params: PhaseFieldParams,
    axis: int = -1,
) -> Array | float:
    """
    Compute the phase-field free energy.

    Supports both single fields with shape `(nx,)` and batches such as
    `(batch, nx)` or trajectories such as `(nt, nx)`.
    """
    density = phase_field_energy_density(u, grid=grid, params=params, axis=axis)
    return periodic_integral(density, grid=grid, axis=axis)


def mass(
    u: NDArray[np.floating],
    *,
    grid: PeriodicGrid1D,
    axis: int = -1,
) -> Array | float:
    """Compute the spatial mass `∫ u dx`."""
    return periodic_integral(u, grid=grid, axis=axis)


def energy_increase(
    energy_values: NDArray[np.floating],
    *,
    axis: int = -1,
) -> Array:
    """
    Return positive one-step energy increases along `axis`.
    """
    e = np.asarray(energy_values, dtype=np.float64)
    delta = np.diff(e, axis=axis)
    return np.maximum(delta, 0.0)


def max_energy_increase(
    energy_values: NDArray[np.floating],
    *,
    axis: int = -1,
) -> float:
    """Return the maximum positive energy increase."""
    inc = energy_increase(energy_values, axis=axis)

    if inc.size == 0:
        return 0.0

    return float(np.max(inc))


def relative_mass_drift(
    mass_values: NDArray[np.floating],
    *,
    reference: float | None = None,
    eps: float = 1e-12,
) -> Array:
    """
    Return relative mass drift from an initial/reference mass.

    Parameters
    ----------
    mass_values:
        Array of masses, usually over time.
    reference:
        Optional reference mass. If omitted, the first value is used.
    eps:
        Small value preventing division by zero.
    """
    m = np.asarray(mass_values, dtype=np.float64)

    if m.size == 0:
        raise ValueError("mass_values must be non-empty.")

    m0 = float(m.flat[0]) if reference is None else float(reference)
    denom = max(abs(m0), eps)

    return np.abs(m - m0) / denom
