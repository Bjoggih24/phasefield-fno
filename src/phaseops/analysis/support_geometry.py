"""Feature geometry utilities for initial-condition support analysis.

This module extracts physically and spectrally meaningful features from
one-dimensional periodic initial conditions. Distance fitting and rollout
joining are intentionally handled separately so that feature definitions
remain independently testable.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, TypeAlias

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.spatial.distance import cdist

from phaseops.data.generate import TrajectoryDataset
from phaseops.grids import PeriodicGrid1D
from phaseops.solvers.spectral import spectral_gradient_1d

Array: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]


FULL_IC_FEATURE_COLUMNS: tuple[str, ...] = (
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

# Backward-compatible name used by the original support-geometry pipeline.
PRIMARY_IC_FEATURE_COLUMNS = FULL_IC_FEATURE_COLUMNS


REDUCED_IC_FEATURE_COLUMNS: tuple[str, ...] = (
    "hf_ratio",
    "gradient_l2",
    "spectral_k95",
    "max_abs",
    "mean",
)


SPECTRAL_IC_FEATURE_COLUMNS: tuple[str, ...] = (
    "hf_ratio",
    "spectral_centroid",
    "spectral_k95",
)


HF_RATIO_ONLY_IC_FEATURE_COLUMNS: tuple[str, ...] = ("hf_ratio",)


SPECTRAL_K95_ONLY_IC_FEATURE_COLUMNS: tuple[str, ...] = ("spectral_k95",)


IC_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "full": FULL_IC_FEATURE_COLUMNS,
    "reduced": REDUCED_IC_FEATURE_COLUMNS,
    "spectral": SPECTRAL_IC_FEATURE_COLUMNS,
    "hf_ratio_only": HF_RATIO_ONLY_IC_FEATURE_COLUMNS,
    "spectral_k95_only": SPECTRAL_K95_ONLY_IC_FEATURE_COLUMNS,
}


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


@dataclass(frozen=True)
class StandardizedFeatureGeometry:
    """
    A standardized Euclidean coordinate system for IC features.

    The geometry stores the feature mean and scale fitted on a designated
    reference table. Only features with nonzero empirical variation are kept.
    """

    name: str
    feature_columns: tuple[str, ...]
    dropped_feature_columns: tuple[str, ...]
    mean: Array
    scale: Array
    n_fit_rows: int

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Geometry name must be non-empty.")

        if not self.feature_columns:
            raise ValueError("At least one active feature column is required.")

        if self.n_fit_rows < 2:
            raise ValueError("A geometry requires at least two fitting rows.")

        expected_shape = (len(self.feature_columns),)

        if self.mean.shape != expected_shape:
            raise ValueError(
                f"mean shape {self.mean.shape} does not match "
                f"active feature count {expected_shape}."
            )

        if self.scale.shape != expected_shape:
            raise ValueError(
                f"scale shape {self.scale.shape} does not match "
                f"active feature count {expected_shape}."
            )

        if not np.all(np.isfinite(self.mean)):
            raise ValueError("Geometry mean contains non-finite values.")

        if not np.all(np.isfinite(self.scale)):
            raise ValueError("Geometry scale contains non-finite values.")

        if np.any(self.scale <= 0.0):
            raise ValueError("All active feature scales must be positive.")


@dataclass(frozen=True)
class EmpiricalSupportModel:
    """One empirical training cloud represented in a fixed feature geometry.

    The standardization geometry and empirical reference cloud are deliberately
    separate. Multiple support models can therefore share one common geometry.
    """

    name: str
    geometry: StandardizedFeatureGeometry
    reference_matrix: Array
    calibration_quantile: float
    k_neighbors: int
    nearest_radius: float
    knn_mean_radius: float
    leave_one_out_nearest_distances: Array
    leave_one_out_knn_mean_distances: Array

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Support-model name must be non-empty.")

        if self.reference_matrix.ndim != 2:
            raise ValueError("reference_matrix must be two-dimensional.")

        if self.reference_matrix.shape[0] < 2:
            raise ValueError("An empirical support model needs at least two rows.")

        if self.reference_matrix.shape[1] != len(self.geometry.feature_columns):
            raise ValueError(
                "Reference matrix feature count does not match its geometry."
            )

        if not np.all(np.isfinite(self.reference_matrix)):
            raise ValueError("Reference matrix contains non-finite values.")

        if not 0.0 < self.calibration_quantile <= 1.0:
            raise ValueError("calibration_quantile must lie in the interval (0, 1].")

        if self.k_neighbors <= 0:
            raise ValueError("k_neighbors must be positive.")

        if self.k_neighbors >= self.reference_matrix.shape[0]:
            raise ValueError(
                "k_neighbors must be smaller than the reference-cloud size "
                "because leave-one-out calibration excludes each point itself."
            )

        expected_shape = (self.reference_matrix.shape[0],)

        if self.leave_one_out_nearest_distances.shape != expected_shape:
            raise ValueError("leave_one_out_nearest_distances has the wrong shape.")

        if self.leave_one_out_knn_mean_distances.shape != expected_shape:
            raise ValueError("leave_one_out_knn_mean_distances has the wrong shape.")

        for radius_name, radius in (
            ("nearest_radius", self.nearest_radius),
            ("knn_mean_radius", self.knn_mean_radius),
        ):
            if not np.isfinite(radius):
                raise ValueError(f"{radius_name} must be finite.")

            if radius < 0.0:
                raise ValueError(f"{radius_name} must be nonnegative.")

    @property
    def n_reference(self) -> int:
        """Number of initial conditions in the empirical support cloud."""
        return int(self.reference_matrix.shape[0])


def _feature_matrix(
    table: pd.DataFrame,
    *,
    feature_columns: Iterable[str],
) -> Array:
    """Extract and validate a finite numeric feature matrix."""
    columns = tuple(feature_columns)

    if not columns:
        raise ValueError("At least one feature column is required.")

    if len(set(columns)) != len(columns):
        raise ValueError("Feature columns must not contain duplicates.")

    missing_columns = [column for column in columns if column not in table.columns]

    if missing_columns:
        raise ValueError(
            "Feature table is missing required columns: " + ", ".join(missing_columns)
        )

    if table.empty:
        raise ValueError("Feature table must contain at least one row.")

    matrix = table.loc[:, list(columns)].to_numpy(
        dtype=np.float64,
        copy=True,
    )

    if matrix.ndim != 2:
        raise ValueError("Feature matrix must be two-dimensional.")

    if not np.all(np.isfinite(matrix)):
        bad_columns = [
            column
            for column, values in zip(
                columns,
                matrix.T,
                strict=True,
            )
            if not np.all(np.isfinite(values))
        ]
        raise ValueError(
            "Feature matrix contains non-finite values in columns: "
            + ", ".join(bad_columns)
        )

    return matrix


def fit_standardized_feature_geometry(
    table: pd.DataFrame,
    *,
    name: str,
    feature_columns: Iterable[str] = PRIMARY_IC_FEATURE_COLUMNS,
    scale_tolerance: float = 1.0e-14,
) -> StandardizedFeatureGeometry:
    """Fit a diagonal standardized Euclidean feature geometry.

    Feature means and population standard deviations are computed from
    ``table``. Columns with empirical scale at or below ``scale_tolerance`` are
    removed from the active geometry.
    """
    if scale_tolerance < 0.0:
        raise ValueError("scale_tolerance must be nonnegative.")

    requested_columns = tuple(feature_columns)
    matrix = _feature_matrix(
        table,
        feature_columns=requested_columns,
    )

    if matrix.shape[0] < 2:
        raise ValueError("Geometry fitting requires at least two rows.")

    mean = np.mean(matrix, axis=0)
    scale = np.std(matrix, axis=0, ddof=0)

    active_mask = scale > scale_tolerance

    if not np.any(active_mask):
        raise ValueError(
            "All requested features have zero or negligible empirical variation."
        )

    active_columns = tuple(
        column
        for column, is_active in zip(
            requested_columns,
            active_mask,
            strict=True,
        )
        if is_active
    )

    dropped_columns = tuple(
        column
        for column, is_active in zip(
            requested_columns,
            active_mask,
            strict=True,
        )
        if not is_active
    )

    return StandardizedFeatureGeometry(
        name=name,
        feature_columns=active_columns,
        dropped_feature_columns=dropped_columns,
        mean=mean[active_mask].astype(np.float64),
        scale=scale[active_mask].astype(np.float64),
        n_fit_rows=int(matrix.shape[0]),
    )


def standardize_feature_table(
    table: pd.DataFrame,
    *,
    geometry: StandardizedFeatureGeometry,
) -> Array:
    """Transform feature-table rows into one fitted standardized geometry."""
    matrix = _feature_matrix(
        table,
        feature_columns=geometry.feature_columns,
    )

    standardized = (matrix - geometry.mean[None, :]) / geometry.scale[None, :]

    return standardized.astype(np.float64)


def pairwise_euclidean_distances(
    query_matrix: NDArray[np.floating],
    reference_matrix: NDArray[np.floating],
) -> Array:
    """Compute Euclidean distances between all query and reference rows."""
    query = np.asarray(query_matrix, dtype=np.float64)
    reference = np.asarray(reference_matrix, dtype=np.float64)

    if query.ndim != 2 or reference.ndim != 2:
        raise ValueError("Both feature matrices must be two-dimensional.")

    if query.shape[0] == 0 or reference.shape[0] == 0:
        raise ValueError("Feature matrices must contain at least one row.")

    if query.shape[1] != reference.shape[1]:
        raise ValueError(
            "Query and reference matrices must have the same feature count."
        )

    if not np.all(np.isfinite(query)):
        raise ValueError("Query matrix contains non-finite values.")

    if not np.all(np.isfinite(reference)):
        raise ValueError("Reference matrix contains non-finite values.")

    distances = cdist(
        query,
        reference,
        metric="euclidean",
    )

    return np.asarray(
        distances,
        dtype=np.float64,
    )


def _nearest_and_knn_mean_distances(
    pairwise_distances: NDArray[np.floating],
    *,
    k_neighbors: int,
) -> tuple[Array, Array]:
    """Return nearest and mean-k-nearest distances for each query row."""
    distances = np.asarray(pairwise_distances, dtype=np.float64)

    if distances.ndim != 2:
        raise ValueError("pairwise_distances must be two-dimensional.")

    if k_neighbors <= 0:
        raise ValueError("k_neighbors must be positive.")

    if k_neighbors > distances.shape[1]:
        raise ValueError("k_neighbors cannot exceed the number of reference points.")

    ordered = np.sort(distances, axis=1)
    nearest = ordered[:, 0]
    knn_mean = np.mean(
        ordered[:, :k_neighbors],
        axis=1,
    )

    return (
        nearest.astype(np.float64),
        knn_mean.astype(np.float64),
    )


def _normalized_support_score(
    distances: NDArray[np.floating],
    *,
    calibration_radius: float,
) -> Array:
    """Normalize distances when within-support calibration is available.

    A zero radius occurs when the chosen feature representation cannot
    distinguish ordinary reference-cloud neighbors. In that case, raw
    distances remain valid but the normalized score is undefined.
    """
    values = np.asarray(
        distances,
        dtype=np.float64,
    )

    if not np.all(np.isfinite(values)):
        raise ValueError("Support distances must be finite before normalization.")

    if not np.isfinite(calibration_radius):
        raise ValueError("calibration_radius must be finite.")

    if calibration_radius < 0.0:
        raise ValueError("calibration_radius must be nonnegative.")

    if calibration_radius == 0.0:
        return np.full(
            values.shape,
            np.nan,
            dtype=np.float64,
        )

    return (values / calibration_radius).astype(np.float64)


def fit_empirical_support_model(
    reference_table: pd.DataFrame,
    *,
    geometry: StandardizedFeatureGeometry,
    name: str,
    calibration_quantile: float = 0.95,
    k_neighbors: int = 5,
) -> EmpiricalSupportModel:
    """Fit empirical support calibration for one reference training cloud.

    Calibration uses leave-one-out distances within the reference cloud.
    The nearest-neighbor score and mean-k-nearest score are normalized by
    separate within-training distance quantiles.
    """
    if not 0.0 < calibration_quantile <= 1.0:
        raise ValueError("calibration_quantile must lie in the interval (0, 1].")

    reference_matrix = standardize_feature_table(
        reference_table,
        geometry=geometry,
    )

    n_reference = reference_matrix.shape[0]

    if n_reference < 2:
        raise ValueError("Reference cloud must contain at least two rows.")

    if k_neighbors <= 0:
        raise ValueError("k_neighbors must be positive.")

    if k_neighbors >= n_reference:
        raise ValueError(
            "k_neighbors must be smaller than the number of reference rows."
        )

    leave_one_out_matrix = pairwise_euclidean_distances(
        reference_matrix,
        reference_matrix,
    )

    np.fill_diagonal(
        leave_one_out_matrix,
        np.inf,
    )

    leave_one_out_nearest, leave_one_out_knn_mean = _nearest_and_knn_mean_distances(
        leave_one_out_matrix,
        k_neighbors=k_neighbors,
    )

    nearest_radius = float(
        np.quantile(
            leave_one_out_nearest,
            calibration_quantile,
        )
    )

    knn_mean_radius = float(
        np.quantile(
            leave_one_out_knn_mean,
            calibration_quantile,
        )
    )

    # A zero calibration radius is valid for discrete or degenerate
    # candidate feature representations. Raw distances remain meaningful,
    # but normalized support scores are undefined and will be recorded as
    # NaN during scoring.

    # if nearest_radius <= 0.0:
    #    raise ValueError(
    #        "Nearest-neighbor calibration radius is zero. "
    #        "The reference cloud may contain too many duplicate feature vectors."
    #    )

    # if knn_mean_radius <= 0.0:
    #    raise ValueError(
    #        "Mean-k-nearest calibration radius is zero. "
    #        "The reference cloud may contain too many duplicate feature vectors."
    #    )

    return EmpiricalSupportModel(
        name=name,
        geometry=geometry,
        reference_matrix=reference_matrix,
        calibration_quantile=float(calibration_quantile),
        k_neighbors=int(k_neighbors),
        nearest_radius=nearest_radius,
        knn_mean_radius=knn_mean_radius,
        leave_one_out_nearest_distances=leave_one_out_nearest,
        leave_one_out_knn_mean_distances=leave_one_out_knn_mean,
    )


def score_feature_table_against_support(
    query_table: pd.DataFrame,
    *,
    support_model: EmpiricalSupportModel,
    exclude_aligned_self: bool = False,
) -> pd.DataFrame:
    """Attach empirical support distances and normalized scores to query rows.

    Parameters
    ----------
    query_table:
        Feature table containing the query initial conditions.
    support_model:
        Fitted empirical support model.
    exclude_aligned_self:
        Set to ``True`` only when the query rows are the same rows, in the same
        order, as the reference cloud. The diagonal self-distance is then
        excluded, producing leave-one-out training scores.
    """
    query_matrix = standardize_feature_table(
        query_table,
        geometry=support_model.geometry,
    )

    distances = pairwise_euclidean_distances(
        query_matrix,
        support_model.reference_matrix,
    )

    if exclude_aligned_self:
        if query_matrix.shape != support_model.reference_matrix.shape:
            raise ValueError(
                "exclude_aligned_self requires query and reference matrices "
                "with identical shapes."
            )

        if not np.allclose(
            query_matrix,
            support_model.reference_matrix,
            rtol=1.0e-12,
            atol=1.0e-12,
        ):
            raise ValueError(
                "exclude_aligned_self requires query rows to match the "
                "reference rows in the same order."
            )

        np.fill_diagonal(
            distances,
            np.inf,
        )

    nearest_distance, knn_mean_distance = _nearest_and_knn_mean_distances(
        distances,
        k_neighbors=support_model.k_neighbors,
    )

    result = query_table.copy()

    result["geometry_name"] = support_model.geometry.name
    result["support_name"] = support_model.name
    result["support_reference_size"] = support_model.n_reference
    result["support_feature_count"] = len(support_model.geometry.feature_columns)
    result["support_k_neighbors"] = support_model.k_neighbors
    result["support_calibration_quantile"] = support_model.calibration_quantile

    result["support_distance_nn"] = nearest_distance
    result["support_distance_knn_mean"] = knn_mean_distance

    result["support_radius_nn"] = support_model.nearest_radius
    result["support_radius_knn_mean"] = support_model.knn_mean_radius

    result["support_score_nn"] = _normalized_support_score(
        nearest_distance,
        calibration_radius=(support_model.nearest_radius),
    )

    result["support_score_knn_mean"] = _normalized_support_score(
        knn_mean_distance,
        calibration_radius=(support_model.knn_mean_radius),
    )

    return result
