"""Tests for initial condition generators."""

from __future__ import annotations

import numpy as np

from phaseops.grids import PeriodicGrid1D
from phaseops.solvers.initial_conditions import (
    small_random_perturbation,
    smooth_random_field,
    tanh_interface_pair,
)


def test_smooth_random_field_shape_and_amplitude() -> None:
    grid = PeriodicGrid1D(n=128, length=1.0)

    u = smooth_random_field(grid, modes=8, amplitude=0.25, mean=0.1, seed=123)

    assert u.shape == (grid.n,)
    assert np.isfinite(u).all()
    assert np.max(np.abs(u - np.mean(u))) <= 0.25 + 1e-12


def test_smooth_random_field_is_reproducible_with_seed() -> None:
    grid = PeriodicGrid1D(n=128, length=1.0)

    u1 = smooth_random_field(grid, seed=123)
    u2 = smooth_random_field(grid, seed=123)

    np.testing.assert_allclose(u1, u2)


def test_tanh_interface_pair_shape_and_range() -> None:
    grid = PeriodicGrid1D(n=128, length=1.0)

    u = tanh_interface_pair(grid, epsilon=0.03, left=0.25, right=0.75)
    assert u.shape == (grid.n,)
    assert np.isfinite(u).all()
    assert np.max(u) <= 1.05
    assert np.min(u) >= -1.05


def test_small_random_perturbation_shape_and_bounds() -> None:
    grid = PeriodicGrid1D(n=64, length=1.0)

    u = small_random_perturbation(grid, base=0.2, amplitude=0.01, seed=123)

    assert u.shape == (grid.n,)
    assert np.isfinite(u).all()
    assert np.max(np.abs(u - 0.2)) <= 0.01 + 1e-12
