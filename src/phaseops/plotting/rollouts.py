"""Plotting utilities for model rollout evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import TypeAlias

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

Array: TypeAlias = NDArray[np.float64]


def save_rollout_heatmaps(
    *,
    reference: NDArray[np.floating],
    prediction: NDArray[np.floating],
    x: NDArray[np.floating],
    t: NDArray[np.floating],
    output_dir: str | Path,
    prefix: str,
    title: str,
) -> None:
    """Save reference, prediction and aboslute-error heatmaps."""
    ref = np.asarray(reference, dtype=np.float64)
    pred = np.asarray(prediction, dtype=np.float64)

    if ref.shape != pred.shape:
        raise ValueError("reference and prediction must have the same shape.")
    if ref.ndim != 2:
        raise ValueError("reference and prediction must have shape (n_time, n_grid).")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    items = [
        ("reference", ref, "Reference"),
        ("prediction", pred, "Prediction"),
        ("aboslute_error", np.abs(pred - ref), "Absolute error"),
    ]

    for name, array, subtitle in items:
        fig, ax = plt.subplots(figsize=(7.0, 4.2))

        image = ax.imshow(
            array,
            aspect="auto",
            origin="lower",
            extent=[float(x[0]), float(x[-1]), float(t[0]), float(t[-1])],
        )

        ax.set_title(f"{title}: {subtitle}")
        ax.set_xlabel("x")
        ax.set_ylabel("t")

        cbar = fig.colorbar(image, ax=ax)
        cbar.set_label("value")

        fig.tight_layout()
        fig.savefig(output_dir / f"{prefix}_{name}.png", dpi=180)
        plt.close(fig)


def save_rollout_error_curve(
    *,
    t: NDArray[np.floating],
    relative_l2: NDArray[np.floating],
    mse: NDArray[np.floating],
    output_path: str | Path,
    title: str,
) -> None:
    """Save rollout curves over time."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax_l2 = plt.subplots(figsize=(7.0, 4.2))

    ax_l2.plot(t, relative_l2, label="Relative L2")
    ax_l2.set_xlabel("t")
    ax_l2.set_ylabel("Relative L2")

    ax_mse = ax_l2.twinx()
    ax_mse.plot(t, mse, linestyle="--", label="MSE")
    ax_mse.set_ylabel("MSE")

    ax_l2.set_title(title)

    lines_1, labels_1 = ax_l2.get_legend_handles_labels()
    lines_2, labels_2 = ax_mse.get_legend_handles_labels()
    ax_l2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="best")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_energy_mass_comparison(
    *,
    t: NDArray[np.floating],
    reference_energy: NDArray[np.floating],
    prediction_energy: NDArray[np.floating],
    reference_mass: NDArray[np.floating],
    prediction_mass: NDArray[np.floating],
    output_path: str | Path,
    title: str,
) -> None:
    """Save energy and mass comparison curves."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax_energy = plt.subplots(figsize=(7.0, 4.2))

    ax_energy.plot(t, reference_energy, label="Reference energy")
    ax_energy.plott(t, prediction_energy, linestyle="--", label="Predicted energy")
    ax_energy.set_xlabel("t")
    ax_energy.set_ylabel("Energy")

    ax_mass = ax_energy.twinx()
    ax_mass.plot(t, reference_mass, linestyle=":", label="Reference mass")
    ax_mass.plot(t, prediction_mass, linestyle="-.", label="Predicted mass")
    ax_mass.set_ylabel("Mass")

    ax_energy.set_title(title)

    lines_1, labels_1 = ax_energy.get_legend_handles_labels()
    lines_2, labels_2 = ax_mass.get_legend_handles_labels()
    ax_energy.legend(lines_1 + lines_2, labels_1 + labels_2, loc="best")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
