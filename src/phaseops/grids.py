"""
Grid dataclasses used throughout the project.

The current solvers use a one-dimensional periodic grid. If the project later
extend to 2D Cahn--Hilliard, we can add a separate PeriodicGrid2D
dataclass without changing the 1D utilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

Array: TypeAlias = NDArray[np.float64]


@dataclass(frozen=True)
class PeriodicGrid1D:
    """
    Uniform one-dimensional periodic grid on ``[0, length)``.

    Parameters
    ----------
    n:
        Number of spatial grid points.
    length:
        Length of the periodic domain.

    """

    n: int
    length: float = 1.0

    def __post_init__(self) -> None:
        if self.n <= 0:
            raise ValueError("n must be positive.")
        if self.length <= 0:
            raise ValueError("length must be positive.")

    @property
    def dx(self) -> float:
        """Uniform grid spacing."""
        return self.length / self.n

    @property
    def x(self) -> Array:
        """Grid points on [0, length)"""
        return np.linspace(
            0.0,
            self.length,
            self.n,
            endpoint=False,
            dtype=np.float64,
        )

    @property
    def angular_frequencies(self) -> Array:
        """
        Angular Fourier frequencies compatible with np.fft.fft.

        NumPy's `fftfreq` returns frequencies in cycles per unit length.
        Multiplying by 2π gives angular frequencies. These are the
        frequencies used in spectral differentiation:
        """
        return 2.0 * np.pi * np.fft.fftfreq(self.n, d=self.dx)
