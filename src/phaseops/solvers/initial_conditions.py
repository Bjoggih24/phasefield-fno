"""Initial condition generators for one-dimensional phase-field PDEs."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from phaseops.grids import PeriodicGrid1D

Array: TypeAlias = NDArray[np.float64]


def _make_rng(seed: int | None = None) -> np.random.Generator:
    """Create a NumPy random generator."""
    return np.random.default_rng(seed)


def _periodic_distance(
    x: NDArray[np.floating],
    *,
    center: float,
    length: float,
) -> Array:
    """Return shortest periodic distance from grid points to a center."""
    delta = np.abs(np.asarray(x, dtype=np.float64) - center)
    return np.minimum(delta, length - delta).astype(np.float64)


def smooth_random_field(
    grid: PeriodicGrid1D,
    *,
    modes: int = 8,
    amplitude: float = 0.5,
    mean: float = 0.0,
    seed: int | None = None,
) -> Array:
    """
    Generate a smooth random periodic field.

    The field is built from a finite Fourier series with coefficients that
    decay like ``1 / m^2``. This gives smooth random initial conditions that
    are useful for PDE trajectory generation.

    Parameters
    ----------
    grid:
        Periodic spatial grid.
    modes:
        Number of Fourier modes used.
    amplitude:
        Maximum absolute deviation from ``mean`` after normalization.
    mean:
        Mean value around which the random field fluctuates.
    seed:
        Optional random seed.

    Returns
    -------
    np.ndarray
        Field with shape ``(grid.n,)``.
    """
    if modes <= 0:
        raise ValueError("modes must be positive.")
    if amplitude < 0:
        raise ValueError("amplitude must be non-negative.")

    rng = _make_rng(seed)
    x = grid.x

    max_mode = min(modes, grid.n // 2 - 1)
    if max_mode <= 0:
        raise ValueError("grid.n is too small for random Fourier initial conditions.")

    field = np.zeros(grid.n, dtype=np.float64)

    for mode in range(1, max_mode + 1):
        omega_x = 2.0 * np.pi * mode * x / grid.length
        scale = 1.0 / mode**2

        a = rng.normal(loc=0.0, scale=scale)
        b = rng.normal(loc=0.0, scale=scale)

        field += a * np.cos(omega_x) + b * np.sin(omega_x)

    field -= float(np.mean(field))

    max_abs = float(np.max(np.abs(field)))
    if max_abs > 0.0:
        field = amplitude * field / max_abs

    return (mean + field).astype(np.float64)


def tanh_interface_pair(
    grid: PeriodicGrid1D,
    *,
    epsilon: float,
    left: float = 0.25,
    right: float = 0.75,
) -> Array:
    """
    Generate an approximate two-interface profile.

    This creates a field that is approximately ``+1`` between ``left`` and
    ``right`` and approximately ``-1`` outside that interval.

    Notes
    -----
    This is not a mathematically exact periodic stationary solution. It is a
    convenient smooth interface-like initial condition.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")
    if not 0.0 <= left < right <= grid.length:
        raise ValueError("Require 0 <= left < right <= grid.length.")

    x = grid.x
    width = np.sqrt(2.0) * epsilon

    left_layer = np.tanh((x - left) / width)
    right_layer = np.tanh((x - right) / width)

    return (left_layer - right_layer - 1.0).astype(np.float64)


def small_random_perturbation(
    grid: PeriodicGrid1D,
    *,
    base: float = 0.0,
    amplitude: float = 0.01,
    seed: int | None = None,
) -> Array:
    """
    Generate a small uniform random perturbation around a base value.

    This is especially useful for Cahn--Hilliard spinodal decomposition
    experiments, where one often starts near a homogeneous state.
    """
    if amplitude < 0:
        raise ValueError("amplitude must be non-negative.")

    rng = _make_rng(seed)
    noise = rng.uniform(low=-amplitude, high=amplitude, size=grid.n)

    return (base + noise).astype(np.float64)


def random_fourier_field(
    grid: PeriodicGrid1D,
    *,
    min_mode: int = 1,
    max_mode: int = 16,
    amplitude: float = 0.5,
    mean: float = 0.0,
    spectral_decay: float = 1.0,
    seed: int | None = None,
) -> Array:
    """
    Generate a random periodic field from a configurable Fourier band.

    Compared with ``smooth_random_field``, this function allows control over
    the minimum mode, maximum mode, and spectral decay. This is useful for
    creating richer in-distribution and out-of-distribution initial conditions.

    The output is normalized so that

        max(abs(u - mean)) <= amplitude

    up to floating-point precision.
    """
    if min_mode <= 0:
        raise ValueError("min_mode must be positive.")
    if max_mode <= 0:
        raise ValueError("max_mode must be positive.")
    if min_mode > max_mode:
        raise ValueError("min_mode must be less than or equal to max_mode.")
    if amplitude < 0:
        raise ValueError("amplitude must be non-negative.")
    if spectral_decay < 0:
        raise ValueError("spectral_decay must be non-negative.")

    max_allowed_mode = grid.n // 2 - 1
    if max_allowed_mode <= 0:
        raise ValueError("grid.n is too small for random Fourier initial conditions.")

    max_mode = min(max_mode, max_allowed_mode)

    if min_mode > max_mode:
        raise ValueError(
            "Requested min_mode is larger than the largest available Fourier mode."
        )

    rng = _make_rng(seed)
    x = grid.x
    field = np.zeros(grid.n, dtype=np.float64)

    for mode in range(min_mode, max_mode + 1):
        omega_x = 2.0 * np.pi * mode * x / grid.length
        scale = 1.0 / mode**spectral_decay if spectral_decay > 0 else 1.0

        a = rng.normal(loc=0.0, scale=scale)
        b = rng.normal(loc=0.0, scale=scale)

        field += a * np.cos(omega_x) + b * np.sin(omega_x)

    field -= float(np.mean(field))

    max_abs = float(np.max(np.abs(field)))
    if max_abs > 0.0:
        field = amplitude * field / max_abs

    return (mean + field).astype(np.float64)


def multi_tanh_interfaces(
    grid: PeriodicGrid1D,
    *,
    epsilon: float,
    n_pairs: int = 2,
    shift: float | None = None,
    seed: int | None = None,
) -> Array:
    """
    Generate a periodic multi-interface tanh-like profile.

    The field alternates between approximately ``-1`` and ``+1`` with
    ``2 * n_pairs`` diffuse interfaces around the periodic domain.

    This is useful for Allen--Cahn experiments with several interfaces.

    Notes
    -----
    The profile is built from ``tanh(sin(...))``. It is not an exact stationary
    solution, but it is smooth, periodic, and interface-like.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")
    if n_pairs <= 0:
        raise ValueError("n_pairs must be positive.")

    if shift is None:
        rng = _make_rng(seed)
        shift = float(rng.uniform(0.0, grid.length))

    shift = float(shift) % grid.length

    x = grid.x
    theta = 2.0 * np.pi * n_pairs * (x - shift) / grid.length

    # Dimensionless width. Near an interface, sin(theta) is locally linear,
    # so this gives a smooth tanh transition controlled by epsilon.
    width = np.sqrt(2.0) * epsilon * (2.0 * np.pi * n_pairs / grid.length)
    width = max(width, 1e-12)

    return np.tanh(np.sin(theta) / width).astype(np.float64)


def localized_bump_field(
    grid: PeriodicGrid1D,
    *,
    n_bumps: int = 3,
    amplitude: float = 0.5,
    mean: float = 0.0,
    width_min: float = 0.03,
    width_max: float = 0.12,
    signed: bool = True,
    seed: int | None = None,
) -> Array:
    """
    Generate a smooth periodic field made from localized Gaussian bumps.

    The bumps use shortest periodic distance, so the field is compatible with
    the periodic domain. After construction, the field is centered and
    normalized so that

        max(abs(u - mean)) <= amplitude

    up to floating-point precision.
    """
    if n_bumps <= 0:
        raise ValueError("n_bumps must be positive.")
    if amplitude < 0:
        raise ValueError("amplitude must be non-negative.")
    if width_min <= 0:
        raise ValueError("width_min must be positive.")
    if width_max <= 0:
        raise ValueError("width_max must be positive.")
    if width_min > width_max:
        raise ValueError("width_min must be less than or equal to width_max.")

    rng = _make_rng(seed)
    x = grid.x
    field = np.zeros(grid.n, dtype=np.float64)

    for _ in range(n_bumps):
        center = float(rng.uniform(0.0, grid.length))
        width = float(rng.uniform(width_min, width_max))
        height = float(rng.uniform(0.5, 1.0))

        if signed:
            height *= float(rng.choice([-1.0, 1.0]))

        distance = _periodic_distance(x, center=center, length=grid.length)
        field += height * np.exp(-0.5 * (distance / width) ** 2)

    field -= float(np.mean(field))

    max_abs = float(np.max(np.abs(field)))
    if max_abs > 0.0:
        field = amplitude * field / max_abs

    return (mean + field).astype(np.float64)
