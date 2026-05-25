"""Plotting utilities for phase-field trajectory datasets."""

from __future__ import annotations

from pathlib import Path
from typing import TypeAlias

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from phaseops.equations.energy import mass, phase_field_energy
from phaseops.equations.parameters import PhaseFieldParams
from phaseops.grids import PeriodicGrid1D

Array: TypeAlias = NDArray[np.float64]


def save_trajectory_heatmap(
    *,
    u: NDArray[np.floating],
    x: NDArray[np.floating],
    t: NDArray[np.floating],
    output_path: str | Path,
    title: str,
) -> None:
    """Save a heatmap of one trajectory.

    Parameters
    ----------
    u:
        Trajectory array with shape ``(n_saved, n_grid)``.
    x:
        Spatial grid with shape ``(n_grid,)``.
    t:
        Saved times with shape ``(n_saved,)``.
    output_path:
        Path where the figure should be saved.
    title:
        Figure title.
    """
    arr = np.asarray(u, dtype=np.float64)

    if arr.ndim != 2:
        raise ValueError("u must have shape (n_saved, n_grid).")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.0, 4.2))

    image = ax.imshow(
        arr,
        aspect="auto",
        origin="lower",
        extent=[float(x[0]), float(x[-1]), float(t[0]), float(t[-1])],
    )

    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("t")

    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label("u(x,t)")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_energy_mass_plot(
    *,
    u: NDArray[np.floating],
    t: NDArray[np.floating],
    grid: PeriodicGrid1D,
    params: PhaseFieldParams,
    output_path: str | Path,
    title: str,
) -> None:
    """Save energy and mass curves for one trajectory.

    The left axis shows phase-field energy, and the right axis shows mass.
    This is useful for checking energy dissipation and mass conservation.
    """
    arr = np.asarray(u, dtype=np.float64)

    if arr.ndim != 2:
        raise ValueError("u must have shape (n_saved, n_grid).")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    energy_values = phase_field_energy(arr, grid=grid, params=params, axis=-1)
    mass_values = mass(arr, grid=grid, axis=-1)

    fig, ax_energy = plt.subplots(figsize=(7.0, 4.2))

    ax_energy.plot(t, energy_values, label="Energy")
    ax_energy.set_xlabel("t")
    ax_energy.set_ylabel("Energy")

    ax_mass = ax_energy.twinx()
    ax_mass.plot(t, mass_values, linestyle="--", label="Mass")
    ax_mass.set_ylabel("Mass")

    ax_energy.set_title(title)

    lines_1, labels_1 = ax_energy.get_legend_handles_labels()
    lines_2, labels_2 = ax_mass.get_legend_handles_labels()
    ax_energy.legend(lines_1 + lines_2, labels_1 + labels_2, loc="best")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
