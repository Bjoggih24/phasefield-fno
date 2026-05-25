"""Cahn--Hilliard equation utilities."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from phaseops.equations.parameters import PhaseFieldParams
from phaseops.grids import PeriodicGrid1D
from phaseops.solvers.spectral import spectral_laplacian_1d

Array: TypeAlias = NDArray[np.float64]


def chemical_potential(
    u: NDArray[np.floating],
    *,
    grid: PeriodicGrid1D,
    params: PhaseFieldParams,
    axis: int = -1,
) -> Array:
    """
    Return the Cahn--Hilliard chemical potential.

    For the standard phase-field energy,

        E[u] = ∫ epsilon^2 / 2 |u_x|^2 + 1/4 (u^2 - 1)^2 dx,

    the variational derivative is

        mu = δE/δu = -epsilon^2 u_xx + u^3 - u.
    """
    arr = np.asarray(u, dtype=np.float64)
    u_xx = spectral_laplacian_1d(arr, grid=grid, axis=axis)

    return -params.epsilon**2 * u_xx + arr**3 - arr


def cahn_hilliard_rhs(
    u: NDArray[np.floating],
    *,
    grid: PeriodicGrid1D,
    params: PhaseFieldParams,
    axis: int = -1,
) -> Array:
    """
    Return the right-hand side of the 1D Cahn--Hilliard equation.

    Equation
    --------
        u_t = M * mu_xx

    where

        mu = -epsilon^2 u_xx + u^3 - u.

    With periodic boundary conditions, the spatial integral of ``u_t`` is
    zero up to numerical precision, so mass is conserved.
    """
    mu = chemical_potential(u, grid=grid, params=params, axis=axis)
    mu_xx = spectral_laplacian_1d(mu, grid=grid, axis=axis)

    return params.mobility * mu_xx
