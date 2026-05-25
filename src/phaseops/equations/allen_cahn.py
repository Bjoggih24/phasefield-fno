"""
Allen-Cahn equation utilites.
"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from phaseops.equations.parameters import PhaseFieldParams
from phaseops.grids import PeriodicGrid1D
from phaseops.solvers.spectral import spectral_laplacian_1d

Array: TypeAlias = NDArray[np.float64]


def allen_cahn_reaction(u: NDArray[np.floating]) -> Array:
    """
    Return the term `u - u^3`.

    For the energy

        E[u] = ∫ epsilon^2 / 2 |u_x|^2 + 1/4 (u^2 - 1)^2 dx,

    the Allen--Cahn equation can be written as

        u_t = epsilon^2 u_xx + u - u^3.
    """
    arr = np.asarray(u, dtype=np.float64)
    return arr - arr**3


def allen_cahn_rhs(
    u: NDArray[np.floating],
    *,
    grid: PeriodicGrid1D,
    params: PhaseFieldParams,
    axis: int = -1,
) -> Array:
    """
    Return the right-hand side of the 1D Allen--Cahn equation.

    Equation
    --------
        u_t = M * (epsilon^2 u_xx + u - u^3)

    where ``M`` is the mobility.
    """
    arr = np.asarray(u, dtype=np.float64)
    u_xx = spectral_laplacian_1d(arr, grid=grid, axis=axis)
    return params.mobility * (params.epsilon**2 * u_xx + allen_cahn_reaction(arr))
