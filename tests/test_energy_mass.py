"""Tests for phase-field energy, mass, and equation RHS utilities."""

from __future__ import annotations

import numpy as np

from phaseops.equations.allen_cahn import allen_cahn_rhs
from phaseops.equations.cahn_hilliard import cahn_hilliard_rhs, chemical_potential
from phaseops.equations.energy import (
    mass,
    max_energy_increase,
    phase_field_energy,
    relative_mass_drift,
)
from phaseops.equations.parameters import PhaseFieldParams
from phaseops.grids import PeriodicGrid1D


def test_energy_of_constant_minimizer_is_zero() -> None:
    grid = PeriodicGrid1D(n=64, length=1.0)
    params = PhaseFieldParams(epsilon=0.05)

    u = np.ones(grid.n)
    e = phase_field_energy(u, grid=grid, params=params)

    assert np.isclose(e, 0.0, atol=1e-12)


def test_energy_of_zero_field_is_domain_length_over_four() -> None:
    grid = PeriodicGrid1D(n=64, length=2.0)
    params = PhaseFieldParams(epsilon=0.05)

    u = np.zeros(grid.n)
    e = phase_field_energy(u, grid=grid, params=params)

    assert np.isclose(e, grid.length / 4.0, atol=1e-12)


def test_mass_of_constant_field() -> None:
    grid = PeriodicGrid1D(n=64, length=3.0)
    value = 2.5

    u = value * np.ones(grid.n)
    m = mass(u, grid=grid)

    assert np.isclose(m, value * grid.length, atol=1e-12)


def test_batch_energy_shape() -> None:
    grid = PeriodicGrid1D(n=64, length=1.0)
    params = PhaseFieldParams(epsilon=0.05)

    x = grid.x
    batch = np.stack(
        [
            np.sin(2.0 * np.pi * x),
            np.cos(2.0 * np.pi * x),
            np.zeros_like(x),
        ],
        axis=0,
    )

    e = phase_field_energy(batch, grid=grid, params=params, axis=-1)

    assert e.shape == (3,)
    assert np.all(e >= 0.0)


def test_allen_cahn_rhs_zero_at_constant_phases() -> None:
    grid = PeriodicGrid1D(n=64, length=1.0)
    params = PhaseFieldParams(epsilon=0.05)

    for value in [-1.0, 1.0]:
        u = value * np.ones(grid.n)
        rhs = allen_cahn_rhs(u, grid=grid, params=params)

        np.testing.assert_allclose(rhs, 0.0, atol=1e-12, rtol=0.0)


def test_cahn_hilliard_rhs_zero_spatial_mean() -> None:
    grid = PeriodicGrid1D(n=128, length=1.0)
    params = PhaseFieldParams(epsilon=0.05)

    x = grid.x
    u = 0.2 * np.sin(2.0 * np.pi * x) + 0.1 * np.cos(6.0 * np.pi * x)

    rhs = cahn_hilliard_rhs(u, grid=grid, params=params)
    rhs_mass = mass(rhs, grid=grid)

    assert np.isclose(rhs_mass, 0.0, atol=1e-9)


def test_chemical_potential_shape_matches_input() -> None:
    grid = PeriodicGrid1D(n=64, length=1.0)
    params = PhaseFieldParams(epsilon=0.05)

    x = grid.x
    u = np.stack(
        [
            np.sin(2.0 * np.pi * x),
            np.cos(2.0 * np.pi * x),
        ],
        axis=0,
    )
    mu = chemical_potential(u, grid=grid, params=params, axis=-1)

    assert mu.shape == u.shape


def test_max_energy_increase() -> None:
    energies = np.array([3.0, 2.0, 1.5, 1.7, 1.6])

    assert np.isclose(max_energy_increase(energies), 0.2)


def test_relative_mass_drift() -> None:
    masses = np.array([2.0, 2.1, 1.9])

    drift = relative_mass_drift(masses)

    expected = np.array([0.0, 0.05, 0.05])

    np.testing.assert_allclose(drift, expected)


def test_invalid_grid_and_params_raise_errors() -> None:
    try:
        PeriodicGrid1D(n=0, length=1.0)
    except ValueError as exc:
        assert "n must be positive" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid grid size.")

    try:
        PhaseFieldParams(epsilon=-0.1)
    except ValueError as exc:
        assert "epsilon must be positive" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid epsilon.")
