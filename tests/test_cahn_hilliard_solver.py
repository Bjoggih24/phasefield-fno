"""Tests for the semi-implicit Cahn--Hilliard solver."""

from __future__ import annotations

import numpy as np

from phaseops.equations.energy import mass, phase_field_energy
from phaseops.equations.parameters import PhaseFieldParams
from phaseops.grids import PeriodicGrid1D
from phaseops.solvers.cahn_hilliard import cahn_hilliard_step, solve_cahn_hilliard
from phaseops.solvers.initial_conditions import smooth_random_field
from phaseops.solvers.trajectory import SolverConfig


def test_cahn_hilliard_step_preserves_constant_fields() -> None:
    grid = PeriodicGrid1D(n=64, length=1.0)
    params = PhaseFieldParams(epsilon=0.05)
    dt = 1e-6

    for value in [-0.5, 0.0, 0.5]:
        u = value * np.ones(grid.n)
        u_next = cahn_hilliard_step(u, grid=grid, params=params, dt=dt)

        np.testing.assert_allclose(u_next, u, atol=1e-12, rtol=0.0)


def test_solve_cahn_hilliard_shapes_and_saved_times() -> None:
    grid = PeriodicGrid1D(n=64, length=1.0)
    params = PhaseFieldParams(epsilon=0.04)
    solver = SolverConfig(dt=1e-6, n_steps=20, save_every=5)

    u0 = smooth_random_field(grid, modes=4, amplitude=0.1, mean=0.05, seed=123)

    trajectory = solve_cahn_hilliard(u0, grid=grid, params=params, solver=solver)

    assert trajectory.equation == "cahn_hilliard"
    assert trajectory.u.shape == (5, grid.n)
    assert trajectory.t.shape == (5,)
    np.testing.assert_allclose(trajectory.t, np.array([0.0, 5e-6, 1e-5, 1.5e-5, 2e-5]))


def test_cahn_hilliard_mass_is_conserved() -> None:
    grid = PeriodicGrid1D(n=128, length=1.0)
    params = PhaseFieldParams(epsilon=0.04)
    solver = SolverConfig(dt=1e-6, n_steps=100, save_every=10)

    u0 = smooth_random_field(grid, modes=6, amplitude=0.1, mean=0.05, seed=123)

    trajectory = solve_cahn_hilliard(u0, grid=grid, params=params, solver=solver)

    masses = mass(trajectory.u, grid=grid, axis=-1)

    np.testing.assert_allclose(masses, masses[0], atol=1e-10, rtol=1e-10)


def test_cahn_hilliard_trajectory_is_finite_and_energy_decreases_overall() -> None:
    grid = PeriodicGrid1D(n=128, length=1.0)
    params = PhaseFieldParams(epsilon=0.04)
    solver = SolverConfig(dt=1e-6, n_steps=100, save_every=1)

    u0 = smooth_random_field(grid, modes=6, amplitude=0.1, mean=0.05, seed=123)

    trajectory = solve_cahn_hilliard(u0, grid=grid, params=params, solver=solver)

    assert np.isfinite(trajectory.u).all()

    energy = phase_field_energy(trajectory.u, grid=grid, params=params, axis=-1)

    assert energy[-1] <= energy[0] + 1e-8
