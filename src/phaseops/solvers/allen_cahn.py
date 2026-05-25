"""Semi-implicit spectral solver for the 1D Allen--Cahn equation."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from phaseops.equations.allen_cahn import allen_cahn_reaction
from phaseops.equations.parameters import PhaseFieldParams
from phaseops.grids import PeriodicGrid1D
from phaseops.solvers.trajectory import SolverConfig, TrajectoryData

Array: TypeAlias = NDArray[np.float64]


def allen_cahn_step(
    u: NDArray[np.floating],
    *,
    grid: PeriodicGrid1D,
    params: PhaseFieldParams,
    dt: float,
) -> Array:
    """
    Advance the Allen--Cahn equation by one semi-implicit step.

    We solve

        u_t = M (epsilon^2 u_xx + u - u^3)

    using implicit treatment of the diffusion term and explicit treatment of
    the nonlinear reaction term:

        (u^{n+1} - u^n) / dt
            = M epsilon^2 u_xx^{n+1} + M (u^n - (u^n)^3).

    In Fourier space this gives

        u_hat^{n+1}
            =
        fft(u^n + dt M (u^n - (u^n)^3))
        /
        (1 + dt M epsilon^2 k^2).
    """
    if dt <= 0:
        raise ValueError("dt must be positive.")

    arr = np.asarray(u, dtype=np.float64)

    if arr.shape != (grid.n,):
        raise ValueError(f"u must have shape ({grid.n},).")

    k = grid.angular_frequencies
    denominator = 1.0 + dt * params.mobility * params.epsilon**2 * k**2

    explicit_part = arr + dt * params.mobility * allen_cahn_reaction(arr)
    next_hat = np.fft.fft(explicit_part) / denominator
    next_u = np.fft.ifft(next_hat)

    return np.real(next_u).astype(np.float64)


def solve_allen_cahn(
    u0: NDArray[np.floating],
    *,
    grid: PeriodicGrid1D,
    params: PhaseFieldParams,
    solver: SolverConfig,
) -> TrajectoryData:
    """
    Simulate the 1D Allen--Cahn equation.

    Parameters
    ----------
    u0:
        Initial condition with shape ``(grid.n,)``.
    grid:
        Periodic spatial grid.
    params:
        Physical phase-field parameters.
    solver:
        Time-stepping configuration.

    Returns
    -------
    TrajectoryData
        Saved trajectory snapshots and metadata.
    """
    u = np.asarray(u0, dtype=np.float64).copy()

    if u.shape != (grid.n,):
        raise ValueError(f"u0 must have shape ({grid.n},).")

    saved_indices = solver.saved_step_indices
    saved_index_set = set(saved_indices)

    snapshots = np.empty((len(saved_indices), grid.n), dtype=np.float64)
    snapshots[0] = u

    save_pos = 1

    for step in range(1, solver.n_steps + 1):
        u = allen_cahn_step(u, grid=grid, params=params, dt=solver.dt)

        if step in saved_index_set:
            snapshots[save_pos] = u
            save_pos += 1

    return TrajectoryData(
        u=snapshots,
        t=solver.saved_times,
        grid=grid,
        params=params,
        solver=solver,
        equation="allen_cahn",
    )
