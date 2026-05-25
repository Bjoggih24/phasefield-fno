"""Tests for periodic spectral derivative utilities."""

from __future__ import annotations

import numpy as np

from phaseops.grids import PeriodicGrid1D
from phaseops.solvers.spectral import (
    spectral_biharmonic_1d,
    spectral_derivative,
    spectral_laplacian_1d,
)


def test_periodic_grid_properties() -> None:
    grid = PeriodicGrid1D(n=16, length=2.0)

    x = grid.x

    assert x.shape == (grid.n,)
    assert np.isclose(x[0], 0.0)
    assert np.isclose(grid.dx, grid.length / grid.n)
    assert x[-1] < grid.length
    assert grid.angular_frequencies.shape == (grid.n,)


def test_first_derivative_of_sine() -> None:
    grid = PeriodicGrid1D(n=128, length=1.0)
    mode = 3

    x = grid.x
    omega = 2.0 * np.pi * mode / grid.length

    u = np.sin(omega * x)
    expected = omega * np.cos(omega * x)

    ux = spectral_derivative(u, grid=grid, order=1)

    np.testing.assert_allclose(ux, expected, atol=1e-10, rtol=1e-10)


def test_second_derivative_of_sine() -> None:
    grid = PeriodicGrid1D(n=128, length=2.0)
    mode = 4

    x = grid.x
    omega = 2.0 * np.pi * mode / grid.length

    u = np.sin(omega * x)
    expected = -(omega**2) * np.sin(omega * x)

    uxx = spectral_laplacian_1d(u, grid=grid)

    np.testing.assert_allclose(uxx, expected, atol=1e-9, rtol=1e-9)


def test_fourth_derivative_of_cosine() -> None:
    grid = PeriodicGrid1D(n=128, length=1.5)
    mode = 2

    x = grid.x
    omega = 2.0 * np.pi * mode / grid.length

    u = np.cos(omega * x)
    expected = omega**4 * np.cos(omega * x)

    uxxxx = spectral_biharmonic_1d(u, grid=grid)

    np.testing.assert_allclose(uxxxx, expected, atol=2e-6, rtol=1e-10)


def test_batched_derivative_along_last_axis() -> None:
    grid = PeriodicGrid1D(n=128, length=1.0)
    x = grid.x

    u1 = np.sin(2.0 * np.pi * x)
    u2 = np.cos(4.0 * np.pi * x)

    batch = np.stack([u1, u2], axis=0)
    derivative = spectral_derivative(batch, grid=grid, order=1, axis=-1)

    assert derivative.shape == batch.shape

    expected_1 = 2.0 * np.pi * np.cos(2.0 * np.pi * x)
    expected_2 = -4.0 * np.pi * np.sin(4.0 * np.pi * x)

    np.testing.assert_allclose(derivative[0], expected_1, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(derivative[1], expected_2, atol=1e-10, rtol=1e-10)


def test_spatial_axis_must_match_grid_size() -> None:
    grid = PeriodicGrid1D(n=128, length=1.0)
    u = np.zeros(64)

    try:
        spectral_derivative(u, grid=grid, order=1)
    except ValueError as exc:
        assert "does not match grid.n" in str(exc)
    else:
        raise AssertionError("Expected ValueError for mismatched grid size.")
