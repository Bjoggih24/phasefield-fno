"""Semi-implicit spectral solver for the 1D Cahn--Hilliard equation."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from phaseops.equations.parameters import PhaseFieldParams
from phaseops.grids import PeriodicGrid1D
from phaseops.solvers.trajectory import SolverConfig, TrajectoryData

Array: TypeAlias = NDArray[np.float64]


def cahn_hilliard_step(
    u: NDArray[np.floating],
    *,
    grid: PeriodicGrid1D,
    params: PhaseFieldParams,
    dt: float,
) -> Array:
    """
    Advance the Cahn--Hilliard equation by one semi-implicit step.

    We solve

        u_t = M * d_xx(mu),
        mu = -epsilon^2 u_xx + u^3 - u.

    Equivalently,

        u_t = -M epsilon^2 u_xxxx + M d_xx(u^3 - u).

    We treat the fourth-order linear term implicitly and the nonlinear term
    explicitly:

        (u^{n+1} - u^n) / dt
            =
        -M epsilon^2 u_xxxx^{n+1}
        + M d_xx((u^n)^3 - u^n).

    In Fourier space:

        u_hat^{n+1}
            =
        [u_hat^n - dt M k^2 fft((u^n)^3 - u^n)]
        /
        [1 + dt M epsilon^2 k^4].

    The zero Fourier mode is unchanged, so the method conserves mass up to
    floating-point error.
    """
    if dt <= 0:
        raise ValueError("dt must be positive.")

    arr = np.asarray(u, dtype=np.float64)

    if arr.shape != (grid.n,):
        raise ValueError(f"u must have shape ({grid.n},).")

    k = grid.angular_frequencies

    nonlinear = arr**3 - arr

    numerator = np.fft.fft(arr) - dt * params.mobility * k**2 * np.fft.fft(nonlinear)
    denominator = 1.0 + dt * params.mobility * params.epsilon**2 * k**4

    next_hat = numerator / denominator
    next_u = np.fft.ifft(next_hat)

    return np.real(next_u).astype(np.float64)


def solve_cahn_hilliard(
    u0: NDArray[np.floating],
    *,
    grid: PeriodicGrid1D,
    params: PhaseFieldParams,
    solver: SolverConfig,
) -> TrajectoryData:
    """
    Simulate the 1D Cahn--Hilliard equation.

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
        u = cahn_hilliard_step(u, grid=grid, params=params, dt=solver.dt)

        if step in saved_index_set:
            snapshots[save_pos] = u
            save_pos += 1

    return TrajectoryData(
        u=snapshots,
        t=solver.saved_times,
        grid=grid,
        params=params,
        solver=solver,
        equation="cahn_hilliard",
    )
