"""
Spectral utilities for one-dimensional periodic grids.

This module contains low-level Fourier/spectral tools used by the
reference solvers, PDE residuals, and physical diagnostics.

Convention
----------
The spatial domain is periodic with length L and grid points

    x_j = j * L / n,    j = 0, ..., n - 1.

We use angular Fourier frequencies, so differentiation satisfies

    d^m u / dx^m = ifft((i k)^m * fft(u)).

The implementation supports batched arrays by differentiating along a
chosen axis.
"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from phaseops.grids import PeriodicGrid1D

Array: TypeAlias = NDArray[np.float64]


def _normalize_axis(axis: int, ndim: int) -> int:
    """Convert a possibly negative axis into a non-negative axis."""
    if not -ndim <= axis < ndim:
        raise ValueError(f"axis={axis} is invalid for array with ndim={ndim}.")

    return axis % ndim


def _validate_spatial_axis(
    u: NDArray[np.floating],
    *,
    grid: PeriodicGrid1D,
    axis: int,
) -> int:
    """Validate that `axis` has length `grid.n` and return normalized axis."""
    if u.ndim == 0:
        raise ValueError("u must have at least one dimension.")

    axis = _normalize_axis(axis=axis, ndim=u.ndim)

    if u.shape[axis] != grid.n:
        raise ValueError(
            f"Spatial axis length {u.shape[axis]} does not match grid.n={grid.n}."
        )

    return axis


def _reshape_for_axis(
    values: NDArray[np.complex128],
    *,
    ndim: int,
    axis: int,
) -> NDArray[np.complex128]:
    """Reshape a 1D array so it broadcasts along `axis`."""
    shape = [1] * ndim
    shape[axis] = values.shape[0]
    return values.reshape(shape)


def spectral_derivative(
    u: NDArray[np.floating],
    *,
    grid: PeriodicGrid1D,
    order: int,
    axis: int = -1,
) -> Array:
    """
    Compute a periodic spectral derivative.

    Parameters
    ----------
    u:
        Input array. Can be one-dimensional or batched.
    grid:
        One-dimensional periodic grid.
    order:
        Derivative order.
    axis:
        Axis corresponding to spatial dimension.

    Returns
    -------
    np.ndarray
        Real-valued derivative array with the same shape as `u`
    """
    if order < 0:
        raise ValueError("order must be non-negative.")

    arr = np.asarray(u, dtype=np.float64)
    axis = _validate_spatial_axis(arr, grid=grid, axis=axis)

    if order == 0:
        return arr.copy()

    k = grid.angular_frequencies.astype(np.complex128)
    multiplier = (1j * k) ** order
    multiplier = _reshape_for_axis(multiplier, ndim=arr.ndim, axis=axis)

    u_hat = np.fft.fft(arr, axis=axis)
    derivative_hat = multiplier * u_hat
    derivative = np.fft.ifft(derivative_hat, axis=axis)

    return np.real(derivative).astype(np.float64)


def spectral_gradient_1d(
    u: NDArray[np.floating],
    *,
    grid: PeriodicGrid1D,
    axis: int = -1,
) -> Array:
    """Return the first derivative `u_x`"""
    return spectral_derivative(u, grid=grid, order=1, axis=axis)


def spectral_laplacian_1d(
    u: NDArray[np.floating],
    *,
    grid: PeriodicGrid1D,
    axis: int = -1,
) -> Array:
    """Return the one-dimensional periodic Laplacian `u_xx`"""

    return spectral_derivative(u, grid=grid, order=2, axis=axis)


def spectral_biharmonic_1d(
    u: NDArray[np.floating],
    *,
    grid: PeriodicGrid1D,
    axis: int = -1,
) -> Array:
    """Return the fourth derivative `u_xxxx`."""
    return spectral_derivative(u, grid=grid, order=4, axis=axis)


def periodic_integral(
    u: NDArray[np.floating],
    *,
    grid: PeriodicGrid1D,
    axis: int = -1,
) -> Array | float:
    """
    Integrate a periodic grid function using the rectangle rule.

    Supports single fields, batches and trajectories.
    """
    arr = np.asarray(u, dtype=np.float64)
    axis = _validate_spatial_axis(arr, grid=grid, axis=axis)

    out = grid.dx * np.sum(arr, axis=axis)

    if np.ndim(out) == 0:
        return float(out)
    return out.astype(np.float64)
