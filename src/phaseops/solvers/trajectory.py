"""Trajectory containers and solver configuration dataclasses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from phaseops.equations.parameters import PhaseFieldParams
from phaseops.grids import PeriodicGrid1D

Array: TypeAlias = NDArray[np.float64]


@dataclass(frozen=True)
class SolverConfig:
    """
    Time-stepping configuration for reference solvers.

    Parameters
    ----------
    dt:
        Time step size.
    n_steps:
        Number of time steps.
    save_every:
        Save every `save_every` steps. The initial condition is always saved.
        The final step is also saved, even if `save_every` does not divide
        `n_steps`.
    """

    dt: float
    n_steps: int
    save_every: int = 1

    def __post_init__(self) -> None:
        if self.dt <= 0:
            raise ValueError("dt must be positive.")
        if self.n_steps <= 0:
            raise ValueError("n_steps must be positive.")
        if self.save_every <= 0:
            raise ValueError("save_every must be positive.")

    @property
    def final_time(self) -> float:
        """Final simulation time."""
        return self.dt * self.n_steps

    @property
    def saved_step_indices(self) -> tuple[int, ...]:
        """
        Integer time-step indices that should be saved.
        """
        indices = list(range(0, self.n_steps + 1, self.save_every))

        if indices[-1] != self.n_steps:
            indices.append(self.n_steps)

        return tuple(indices)

    @property
    def saved_times(self) -> Array:
        """
        Physical times corresponding to saved step indices."""
        return self.dt * np.asarray(self.saved_step_indices, dtype=np.float64)


@dataclass(frozen=True)
class TrajectoryData:
    """
    Container for one simulated PDE trajectory.

    Attributes
    ----------
    u:
        Saved solution snapshots with saved ``(n_saved, grid.n)``.
    t:
        Saved times with shape ``(n_saved,)``.
    grid:
        Spatial grid.
    params:
        Physical phase-field parameters.
    solver:
        Solver configuration.
    equation:
        Name of the equation, for example ``"allen_cahn"``.
    """

    u: Array
    t: Array
    grid: PeriodicGrid1D
    params: PhaseFieldParams
    solver: SolverConfig
    equation: str

    def __post_init__(self) -> None:
        if self.u.ndim != 2:
            raise ValueError("u must have shape (n_saved, grid.n).")
        if self.u.shape[1] != self.grid.n:
            raise ValueError(
                f"u.shape[1]={self.u.shape[1]} does not match grid.n={self.grid.n}."
            )
        if self.t.ndim != 1:
            raise ValueError("t must be one-dimensional.")
        if self.t.shape[0] != self.u.shape[0]:
            raise ValueError("t and u must have the same number of saved snapshots.")
        if not self.equation:
            raise ValueError("equation must be a non-empty string.")

    @property
    def n_saved(self) -> int:
        """Number of saved snapshots."""
        return self.u.shape[0]

    @property
    def n_grid(self) -> int:
        """Number of spatial grid points."""
        return self.u.shape[1]

    @property
    def initial_state(self) -> Array:
        """Initial condition."""
        return self.u[0].copy()

    @property
    def final_state(self) -> Array:
        """Final saved state."""
        return self.u[-1].copy()
