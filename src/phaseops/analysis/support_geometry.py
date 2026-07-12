"""Feature geometry utilities for initial-condition support analysis.

This module extracts physically and spectrally meaningful features from
one-dimensional periodic initial conditions. Distance fitting and rollout
joining are intentionally handled separately so that feature definitions
remain independently testable.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, TypeAlias

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from phaseops.data.generate import TrajectoryDataset
from phaseops.grids import PeriodicGrid1D
from phaseops.solvers.spectral import spectral_gradient_1d

Array: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]


PRIMARY_IC_FEATURE_COLUMNS: tuple[str, ...] = (
    "hf_ratio",
    "hf_power",
    "gradient_l2",
    "total_variation",
    "spectral_centroid",
    "spectral_k95",
    "max_abs",
    "mean",
    "std",
)


def periodic_grid_from_dataset(dataset: TrajectoryDataset) -> PeriodicGrid1D:
    """Construct the periodic grid associated with a trajectory dataset.

    The stored metadata are used when available. A uniform-grid fallback is
    provided for older datasets that may not contain full grid metadata.
    """
    grid_metadata = dataset.metadata.get("grid", {})

    if isinstance(grid_metadata, dict):
        metadata_n = grid_metadata.get("n")
        metadata_length = grid_metadata.get("length")

        if metadata_n is not None and metadata_length is not None:
            grid = PeriodicGrid1D(
                n=int(metadata_n),
                length=float(metadata_length),
            )

            if grid.n != dataset.n_grid:
                raise ValueError(
                    "Dataset grid metadata do not match the trajectory shape: "
                    f"metadata n={grid.n}, trajectory n={dataset.n_grid}."
                )

            return grid

    if dataset.n_grid < 2:
        raise ValueError(
            "Cannot infer periodic grid length from fewer than two grid points."
        )

    coordinate_differences = np.diff(dataset.x)

    if not np.allclose(
        coordinate_differences,
        coordinate_differences[0],
        rtol=1e-10,
        atol=1e-12,
    ):
        raise ValueError("Dataset spatial coordinates must form a uniform grid.")

    length = float(coordinate_differences[0] * dataset.n_grid)

    return PeriodicGrid1D(
        n=dataset.n_grid,
        length=length,
    )


def _validate_field(
    u: NDArray[np.floating],
    *,
    grid: PeriodicGrid1D,
) -> Array:
    """Validate and return one real-valued field on the supplied grid."""
    arr = np.asarray(u, dtype=np.float64)

    if arr.ndim != 1:
        raise ValueError(
            "Initial-condition feature extraction expects a one-dimensional "
            f"field, got shape {arr.shape}."
        )

    if arr.shape != (grid.n,):
        raise ValueError(
            f"Field shape {arr.shape} does not match grid shape {(grid.n,)}."
        )

    if not np.all(np.isfinite(arr)):
        raise ValueError("Initial condition contains non-finite values.")

    return arr


def _validate_high_frequency_cutoff(
    cutoff: int,
    *,
    grid: PeriodicGrid1D,
) -> None:
    """Validate a nonnegative Fourier-mode cutoff."""
    maximum_mode = grid.n // 2

    if cutoff < 0:
        raise ValueError("high_frequency_cutoff must be nonnegative.")

    if cutoff > maximum_mode:
        raise ValueError(
            "high_frequency_cutoff cannot exceed the Nyquist mode: "
            f"cutoff={cutoff}, Nyquist mode={maximum_mode}."
        )


def one_sided_parseval_power(
    u: NDArray[np.floating],
    *,
    grid: PeriodicGrid1D,
) -> tuple[IntArray, Array]:
    """Return mode indices and Parseval-correct one-sided Fourier power.

    NumPy's real FFT stores only nonnegative Fourier modes. Interior positive
    modes represent matching positive and negative frequencies, so their power
    is doubled. The spectrum is normalized so that its sum equals the discrete
    mean-square value of the field.
    """
    arr = _validate_field(u, grid=grid)

    coefficients = np.fft.rfft(arr)
    power = np.abs(coefficients) ** 2

    if grid.n > 1:
        if grid.n % 2 == 0:
            # Do not double the zero mode or the Nyquist mode.
            power[1:-1] *= 2.0
        else:
            # For odd grid sizes there is no unpaired Nyquist mode.
            power[1:] *= 2.0

    power = power / float(grid.n**2)
    modes = np.arange(power.size, dtype=np.int64)

    return modes, power.astype(np.float64)


def periodic_total_variation(
    u: NDArray[np.floating],
    *,
    grid: PeriodicGrid1D,
) -> float:
    """Compute discrete total variation with periodic wrap-around."""
    arr = _validate_field(u, grid=grid)
    increments = np.roll(arr, shift=-1) - arr

    return float(np.sum(np.abs(increments)))


def extract_initial_condition_features(
    u: NDArray[np.floating],
    *,
    grid: PeriodicGrid1D,
    high_frequency_cutoff: int = 18,
) -> dict[str, float | int]:
    """Extract spectral, differential, and scalar IC features.

    Modes strictly greater than ``high_frequency_cutoff`` are classified as
    high frequency.
    """
    arr = _validate_field(u, grid=grid)
    _validate_high_frequency_cutoff(
        high_frequency_cutoff,
        grid=grid,
    )

    modes, power = one_sided_parseval_power(arr, grid=grid)

    total_power = float(np.sum(power))
    high_mask = modes > high_frequency_cutoff
    high_power = float(np.sum(power[high_mask]))

    if total_power <= np.finfo(np.float64).eps:
        high_ratio = 0.0
        spectral_centroid = 0.0
        spectral_k95 = 0
        dominant_mode = 0
    else:
        high_ratio = high_power / total_power
        spectral_centroid = float(np.sum(modes * power) / total_power)

        cumulative_power = np.cumsum(power)
        spectral_k95 = int(
            np.searchsorted(
                cumulative_power,
                0.95 * total_power,
                side="left",
            )
        )

        nonzero_mode_power = power[1:]
        if (
            nonzero_mode_power.size == 0
            or float(np.sum(nonzero_mode_power)) <= np.finfo(np.float64).eps
        ):
            dominant_mode = 0
        else:
            dominant_mode = int(np.argmax(nonzero_mode_power) + 1)

    gradient = spectral_gradient_1d(arr, grid=grid)
    gradient_l2 = float(
        np.sqrt(
            grid.dx
            * np.sum(
                gradient**2,
                dtype=np.float64,
            )
        )
    )

    return {
        # Primary support-geometry features.
        "hf_ratio": high_ratio,
        "hf_power": high_power,
        "gradient_l2": gradient_l2,
        "total_variation": periodic_total_variation(arr, grid=grid),
        "spectral_centroid": spectral_centroid,
        "spectral_k95": spectral_k95,
        "max_abs": float(np.max(np.abs(arr))),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        # Audit features retained for diagnostics but excluded from the
        # primary standardized Euclidean geometry by default.
        "total_spectral_power": total_power,
        "dominant_mode": dominant_mode,
    }


def _trajectory_metadata_lookup(
    dataset: TrajectoryDataset,
) -> dict[int, dict[str, Any]]:
    """Return trajectory metadata keyed by trajectory index."""
    raw_metadata = dataset.metadata.get("trajectory_metadata", [])

    if not isinstance(raw_metadata, list):
        return {}

    lookup: dict[int, dict[str, Any]] = {}

    for fallback_index, item in enumerate(raw_metadata):
        if not isinstance(item, dict):
            continue

        raw_index = item.get("trajectory_index", fallback_index)
        lookup[int(raw_index)] = item

    return lookup


def _flatten_initial_condition_metadata(
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Flatten IC family and scalar generator parameters."""
    initial_condition = metadata.get("initial_condition", {})

    if not isinstance(initial_condition, dict):
        return {"ic_kind": "unknown"}

    row: dict[str, Any] = {
        "ic_kind": str(initial_condition.get("kind", "unknown")),
    }

    parameters = initial_condition.get("parameters", {})

    if not isinstance(parameters, dict):
        return row

    scalar_types = (
        str,
        int,
        float,
        bool,
        np.integer,
        np.floating,
        np.bool_,
    )

    for key, value in parameters.items():
        if value is None or isinstance(value, scalar_types):
            row[f"ic_param_{key}"] = value

    return row


def build_initial_condition_feature_table(
    dataset: TrajectoryDataset,
    *,
    indices: Iterable[int],
    dataset_name: str,
    split_name: str,
    high_frequency_cutoff: int = 18,
) -> pd.DataFrame:
    """Build one feature-table row per selected trajectory initial condition."""
    if not dataset_name:
        raise ValueError("dataset_name must be non-empty.")

    if not split_name:
        raise ValueError("split_name must be non-empty.")

    selected_indices = np.asarray(list(indices), dtype=np.int64)

    if selected_indices.ndim != 1:
        raise ValueError("indices must define a one-dimensional sequence.")

    if selected_indices.size == 0:
        raise ValueError("At least one trajectory index is required.")

    if np.any(selected_indices < 0) or np.any(
        selected_indices >= dataset.n_trajectories
    ):
        raise IndexError(
            "Trajectory indices must lie between zero and "
            f"{dataset.n_trajectories - 1}."
        )

    if np.unique(selected_indices).size != selected_indices.size:
        raise ValueError("Trajectory indices must not contain duplicates.")

    grid = periodic_grid_from_dataset(dataset)
    metadata_lookup = _trajectory_metadata_lookup(dataset)

    rows: list[dict[str, Any]] = []

    for trajectory_index_raw in selected_indices:
        trajectory_index = int(trajectory_index_raw)
        initial_condition = dataset.trajectories[trajectory_index, 0]

        row: dict[str, Any] = {
            "dataset": dataset_name,
            "split": split_name,
            "trajectory_index": trajectory_index,
            "equation": dataset.equation,
            "epsilon": float(dataset.epsilons[trajectory_index]),
            "mobility": float(dataset.mobilities[trajectory_index]),
            "trajectory_seed": int(dataset.seeds[trajectory_index]),
            "high_frequency_cutoff": int(high_frequency_cutoff),
        }

        row.update(
            _flatten_initial_condition_metadata(
                metadata_lookup.get(trajectory_index, {})
            )
        )
        row.update(
            extract_initial_condition_features(
                initial_condition,
                grid=grid,
                high_frequency_cutoff=high_frequency_cutoff,
            )
        )

        rows.append(row)

    return pd.DataFrame(rows)
