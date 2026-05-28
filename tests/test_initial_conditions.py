"""Tests for initial condition generators."""

from __future__ import annotations

import numpy as np

from phaseops.grids import PeriodicGrid1D
from phaseops.solvers.initial_conditions import (
    localized_bump_field,
    multi_tanh_interfaces,
    random_fourier_field,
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


def test_random_fourier_field_shape_mean_and_amplitude() -> None:
    grid = PeriodicGrid1D(n=128, length=1.0)

    u = random_fourier_field(
        grid,
        min_mode=3,
        max_mode=12,
        amplitude=0.3,
        mean=0.05,
        spectral_decay=1.5,
        seed=123,
    )

    assert u.shape == (grid.n,)
    assert np.isfinite(u).all()
    assert abs(float(np.mean(u)) - 0.05) < 1e-12
    assert np.max(np.abs(u - np.mean(u))) <= 0.3 + 1e-12


def test_random_fourier_field_is_reproducible_with_seed() -> None:
    grid = PeriodicGrid1D(n=128, length=1.0)

    u1 = random_fourier_field(grid, min_mode=2, max_mode=10, seed=123)
    u2 = random_fourier_field(grid, min_mode=2, max_mode=10, seed=123)

    np.testing.assert_allclose(u1, u2)


def test_multi_tanh_interfaces_shape_range_and_reproducibility() -> None:
    grid = PeriodicGrid1D(n=128, length=1.0)

    u1 = multi_tanh_interfaces(grid, epsilon=0.03, n_pairs=2, seed=123)
    u2 = multi_tanh_interfaces(grid, epsilon=0.03, n_pairs=2, seed=123)

    assert u1.shape == (grid.n,)
    assert np.isfinite(u1).all()
    assert np.max(u1) <= 1.0 + 1e-12
    assert np.min(u1) >= -1.0 - 1e-12
    assert np.max(u1) > 0.9
    assert np.min(u1) < -0.9

    np.testing.assert_allclose(u1, u2)


def test_localized_bump_field_shape_mean_and_amplitude() -> None:
    grid = PeriodicGrid1D(n=128, length=1.0)

    u = localized_bump_field(
        grid,
        n_bumps=4,
        amplitude=0.25,
        mean=-0.1,
        width_min=0.03,
        width_max=0.08,
        seed=123,
    )

    assert u.shape == (grid.n,)
    assert np.isfinite(u).all()
    assert abs(float(np.mean(u)) + 0.1) < 1e-12
    assert np.max(np.abs(u - np.mean(u))) <= 0.25 + 1e-12


def test_localized_bump_field_is_reproducible_with_seed() -> None:
    grid = PeriodicGrid1D(n=128, length=1.0)

    u1 = localized_bump_field(grid, seed=123)
    u2 = localized_bump_field(grid, seed=123)

    np.testing.assert_allclose(u1, u2)
