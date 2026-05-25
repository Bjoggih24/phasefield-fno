"""Tests for the semi-implicit Allen--Cahn solver."""

from __future__ import annotations

import numpy as np

from phaseops.equations.energy import phase_field_energy
from phaseops.equations.parameters import PhaseFieldParams
from phaseops.grids import PeriodicGrid1D
from phaseops.solvers.allen_cahn import allen_cahn_step, solve_allen_cahn
from phaseops.solvers.initial_conditions import smooth_random_field
from phaseops.solvers.trajectory import SolverConfig


def test_allen_cahn_step_preserves_constant_phases() -> None:
    grid = PeriodicGrid1D(n=64, length=1.0)
    params = PhaseFieldParams(epsilon=0.05)
    dt = 1e-4

    for value in [-1.0, 1.0]:
        u = value * np.ones(grid.n)
        u_next = allen_cahn_step(u, grid=grid, params=params, dt=dt)

        np.testing.assert_allclose(u_next, u, atol=1e-12, rtol=0.0)


def test_solve_allen_cahn_shapes_and_saved_times() -> None:
    grid = PeriodicGrid1D(n=64, length=1.0)
    params = PhaseFieldParams(epsilon=0.05)
    solver = SolverConfig(dt=1e-4, n_steps=20, save_every=5)

    u0 = smooth_random_field(grid, modes=4, amplitude=0.2, seed=123)

    trajectory = solve_allen_cahn(u0, grid=grid, params=params, solver=solver)

    assert trajectory.equation == "allen_cahn"
    assert trajectory.u.shape == (5, grid.n)
    assert trajectory.t.shape == (5,)
    np.testing.assert_allclose(
        trajectory.t, np.array([0.0, 0.0005, 0.001, 0.0015, 0.002])
    )


def test_solve_allen_cahn_saves_final_step_even_if_not_divisible() -> None:
    grid = PeriodicGrid1D(n=64, length=1.0)
    params = PhaseFieldParams(epsilon=0.05)
    solver = SolverConfig(dt=1e-4, n_steps=22, save_every=5)

    u0 = smooth_random_field(grid, modes=4, amplitude=0.2, seed=123)

    trajectory = solve_allen_cahn(u0, grid=grid, params=params, solver=solver)

    np.testing.assert_allclose(
        trajectory.t, np.array([0.0, 0.0005, 0.001, 0.0015, 0.002, 0.0022])
    )


def test_allen_cahn_trajectory_is_finite_and_energy_decreases_overall() -> None:
    grid = PeriodicGrid1D(n=128, length=1.0)
    params = PhaseFieldParams(epsilon=0.05)
    solver = SolverConfig(dt=1e-4, n_steps=100, save_every=1)

    u0 = smooth_random_field(grid, modes=6, amplitude=0.25, seed=123)

    trajectory = solve_allen_cahn(u0, grid=grid, params=params, solver=solver)

    assert np.isfinite(trajectory.u).all()

    energy = phase_field_energy(trajectory.u, grid=grid, params=params, axis=-1)

    assert energy[-1] <= energy[0] + 1e-8
