"""Aggregation utilities for formal Allen--Cahn support-ladder rollouts."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from phaseops.analysis.metric_comparison import (
    spearman_correlation,
)

DEFAULT_SUPPORT_LEVELS: tuple[str, ...] = (
    "s0",
    "s1",
    "s2",
    "s3",
)

DEFAULT_SHELLS: tuple[str, ...] = (
    "a0",
    "a1",
    "a2",
    "a3",
    "a4",
)

DEFAULT_MODEL_SEEDS: tuple[int, ...] = (
    5101,
    5102,
    5103,
)

FROZEN_FEATURE_COLUMNS: tuple[str, ...] = (
    "hf_ratio",
    "gradient_l2",
    "spectral_k95",
    "max_abs",
    "mean",
)

REQUIRED_ROLLOUT_COLUMNS: tuple[str, ...] = (
    "trajectory_index",
    "prediction_mode",
    "mass_projection",
    "ic_kind",
    "epsilon",
    "mobility",
    "model_relative_l2_final",
    "model_relative_l2_mean",
    "model_relative_l2_max",
    "model_mse_final",
    "persistence_relative_l2_final",
    "persistence_relative_l2_mean",
    "persistence_relative_l2_max",
    "prediction_energy_final",
    "prediction_max_energy_increase",
    "reference_energy_final",
    "reference_max_energy_increase",
    "prediction_max_abs_mass_drift",
    "reference_max_abs_mass_drift",
)

PRIMARY_DISTANCE_COLUMN = "support_distance_knn_mean"


def _require_columns(
    table: pd.DataFrame,
    *,
    columns: Sequence[str],
    table_name: str,
) -> None:
    if table.empty:
        raise ValueError(f"{table_name} must be non-empty.")

    missing = [column for column in columns if column not in table.columns]

    if missing:
        raise ValueError(f"{table_name} is missing columns: " + ", ".join(missing))


def _require_unique(
    table: pd.DataFrame,
    *,
    columns: Sequence[str],
    table_name: str,
) -> None:
    duplicated = table.duplicated(
        list(columns),
        keep=False,
    )

    if duplicated.any():
        duplicate_rows = table.loc[
            duplicated,
            list(columns),
        ]

        raise ValueError(
            f"{table_name} contains duplicate keys:\n"
            + duplicate_rows.to_string(index=False)
        )


def _quantile(
    values: np.ndarray,
    probability: float,
) -> float:
    return float(
        np.quantile(
            values,
            probability,
        )
    )


def load_formal_ladder_rollouts(
    root: str | Path,
    *,
    support_levels: Sequence[str] = (DEFAULT_SUPPORT_LEVELS),
    shells: Sequence[str] = DEFAULT_SHELLS,
    model_seeds: Sequence[int] = (DEFAULT_MODEL_SEEDS),
    expected_trajectories: int = 128,
) -> pd.DataFrame:
    """Load and validate every formal-ladder rollout CSV."""
    root_path = Path(root)

    frames: list[pd.DataFrame] = []

    for support_level in support_levels:
        for model_seed in model_seeds:
            for shell in shells:
                path = (
                    root_path
                    / f"support_{support_level}"
                    / f"seed{model_seed}"
                    / f"shell_{shell}"
                    / "rollout_metrics.csv"
                )

                if not path.is_file():
                    raise FileNotFoundError("Missing formal-ladder rollout: " f"{path}")

                table = pd.read_csv(
                    path,
                    low_memory=False,
                )

                _require_columns(
                    table,
                    columns=(REQUIRED_ROLLOUT_COLUMNS),
                    table_name=str(path),
                )

                if len(table) != expected_trajectories:
                    raise ValueError(
                        f"{path} contains {len(table)} "
                        "trajectories rather than "
                        f"{expected_trajectories}."
                    )

                _require_unique(
                    table,
                    columns=("trajectory_index",),
                    table_name=str(path),
                )

                indices = np.sort(table["trajectory_index"].to_numpy(dtype=np.int64))

                expected_indices = np.arange(
                    expected_trajectories,
                    dtype=np.int64,
                )

                if not np.array_equal(
                    indices,
                    expected_indices,
                ):
                    raise ValueError(
                        f"{path} does not contain the " "expected trajectory indices."
                    )

                if set(table["prediction_mode"].astype(str)) != {"residual"}:
                    raise ValueError(
                        f"{path} contains an unexpected " "prediction mode."
                    )

                mass_values = set(table["mass_projection"].astype(str).str.lower())

                if not mass_values.issubset({"false", "0"}):
                    raise ValueError(f"{path} unexpectedly uses " "mass projection.")

                if set(table["ic_kind"].astype(str)) != {"random_fourier"}:
                    raise ValueError(f"{path} contains a non-Fourier IC.")

                numeric_columns = [
                    column
                    for column in REQUIRED_ROLLOUT_COLUMNS
                    if column
                    not in {
                        "prediction_mode",
                        "mass_projection",
                        "ic_kind",
                    }
                ]

                numeric_values = table[numeric_columns].to_numpy(dtype=np.float64)

                if not np.isfinite(numeric_values).all():
                    raise ValueError(f"{path} contains non-finite metrics.")

                table = table.copy()
                table.insert(
                    0,
                    "support_level",
                    str(support_level),
                )
                table.insert(
                    1,
                    "model_seed",
                    int(model_seed),
                )
                table.insert(
                    2,
                    "shell",
                    str(shell),
                )
                table["source_path"] = str(path)

                frames.append(table)

    result = pd.concat(
        frames,
        ignore_index=True,
    )

    _require_unique(
        result,
        columns=(
            "support_level",
            "model_seed",
            "shell",
            "trajectory_index",
        ),
        table_name="combined rollout table",
    )

    return result


def load_formal_ladder_distances(
    path: str | Path,
    *,
    support_levels: Sequence[str] = (DEFAULT_SUPPORT_LEVELS),
    shells: Sequence[str] = DEFAULT_SHELLS,
    expected_trajectories: int = 128,
) -> pd.DataFrame:
    """Load and validate frozen shell-to-support distances."""
    input_path = Path(path)

    if not input_path.is_file():
        raise FileNotFoundError(f"Distance table does not exist: {input_path}")

    table = pd.read_csv(
        input_path,
        low_memory=False,
    )

    key_columns = (
        "support_level",
        "shell",
        "trajectory_index",
    )

    _require_columns(
        table,
        columns=(
            *key_columns,
            PRIMARY_DISTANCE_COLUMN,
        ),
        table_name="formal distance table",
    )

    table = table.copy()
    table["support_level"] = table["support_level"].astype(str)
    table["shell"] = table["shell"].astype(str)

    _require_unique(
        table,
        columns=key_columns,
        table_name="formal distance table",
    )

    expected_rows = len(support_levels) * len(shells) * expected_trajectories

    if len(table) != expected_rows:
        raise ValueError(
            "Formal distance table contains "
            f"{len(table)} rows rather than "
            f"{expected_rows}."
        )

    if set(table["support_level"].unique()) != set(support_levels):
        raise ValueError("Formal distance table contains " "unexpected support levels.")

    if set(table["shell"].unique()) != set(shells):
        raise ValueError("Formal distance table contains " "unexpected shells.")

    if not np.isfinite(table[PRIMARY_DISTANCE_COLUMN].to_numpy(dtype=np.float64)).all():
        raise ValueError(
            "Formal distance table contains " "non-finite primary distances."
        )

    return table


def join_rollouts_with_distances(
    rollouts: pd.DataFrame,
    distances: pd.DataFrame,
) -> pd.DataFrame:
    """Attach model-relative frozen distance to every seed rollout."""
    key_columns = [
        "support_level",
        "shell",
        "trajectory_index",
    ]

    _require_columns(
        rollouts,
        columns=(
            *key_columns,
            "model_seed",
        ),
        table_name="rollout table",
    )

    _require_columns(
        distances,
        columns=(
            *key_columns,
            PRIMARY_DISTANCE_COLUMN,
        ),
        table_name="distance table",
    )

    payload_columns = [
        column
        for column in distances.columns
        if (
            column in key_columns
            or column.startswith("support_")
            or column in FROZEN_FEATURE_COLUMNS
        )
    ]

    distance_payload = distances[payload_columns].copy()

    joined = rollouts.merge(
        distance_payload,
        on=key_columns,
        how="left",
        validate="many_to_one",
    )

    if len(joined) != len(rollouts):
        raise ValueError("Distance join changed the rollout row count.")

    if joined[PRIMARY_DISTANCE_COLUMN].isna().any():
        raise ValueError("Some rollout rows are missing frozen distance.")

    return joined


def aggregate_rollouts_by_trajectory(
    joined: pd.DataFrame,
    *,
    expected_model_seeds: int = 3,
    energy_tolerance: float = 1.0e-12,
) -> pd.DataFrame:
    """Average model-dependent metrics across model seeds."""
    key_columns = [
        "support_level",
        "shell",
        "trajectory_index",
    ]

    _require_columns(
        joined,
        columns=(
            *key_columns,
            "model_seed",
            PRIMARY_DISTANCE_COLUMN,
        ),
        table_name="joined rollout table",
    )

    grouped = joined.groupby(
        key_columns,
        sort=True,
        dropna=False,
    )

    seed_counts = grouped["model_seed"].nunique()

    if not (seed_counts == expected_model_seeds).all():
        raise ValueError(
            "Trajectory groups do not all contain "
            f"{expected_model_seeds} model seeds."
        )

    static_columns = [
        column
        for column in joined.columns
        if (
            column not in key_columns
            and (
                column
                in {
                    "ic_kind",
                    "epsilon",
                    "mobility",
                }
                or column.startswith(
                    (
                        "persistence_",
                        "reference_",
                        "support_",
                    )
                )
                or column in FROZEN_FEATURE_COLUMNS
            )
        )
    ]

    if static_columns:
        static_cardinality = grouped[static_columns].nunique(dropna=False)

        nonconstant = [
            column
            for column in static_columns
            if (static_cardinality[column] > 1).any()
        ]

        if nonconstant:
            raise ValueError(
                "Seed-invariant columns vary across "
                "model seeds: " + ", ".join(nonconstant)
            )

    variable_columns = [
        column
        for column in joined.columns
        if (
            column != "model_seed"
            and column.startswith(
                (
                    "model_",
                    "prediction_",
                )
            )
            and pd.api.types.is_numeric_dtype(joined[column])
        )
    ]

    static = grouped[static_columns].first()

    means = grouped[variable_columns].mean().add_suffix("_seed_mean")

    standard_deviations = grouped[variable_columns].std(ddof=1).add_suffix("_seed_std")

    minima = grouped[variable_columns].min().add_suffix("_seed_min")

    maxima = grouped[variable_columns].max().add_suffix("_seed_max")

    result = pd.concat(
        [
            static,
            means,
            standard_deviations,
            minima,
            maxima,
        ],
        axis=1,
    ).reset_index()

    result["n_model_seeds"] = expected_model_seeds

    persistence = np.maximum(
        result["persistence_relative_l2_final"].to_numpy(dtype=np.float64),
        1.0e-12,
    )

    final_error = result["model_relative_l2_final_seed_mean"].to_numpy(dtype=np.float64)

    result["model_to_persistence_final_ratio"] = final_error / persistence

    result["model_beats_persistence_final"] = final_error < persistence

    result["prediction_energy_final_abs_error"] = np.abs(
        result["prediction_energy_final_seed_mean"] - result["reference_energy_final"]
    )

    reference_energy_scale = np.maximum(
        np.abs(result["reference_energy_final"].to_numpy(dtype=np.float64)),
        1.0e-12,
    )

    result["prediction_energy_final_relative_error"] = (
        result["prediction_energy_final_abs_error"].to_numpy(dtype=np.float64)
        / reference_energy_scale
    )

    result["prediction_energy_violation_any_seed"] = (
        result["prediction_max_energy_increase_seed_max"] > energy_tolerance
    )

    return result


def summarize_by_support_seed_shell(
    joined: pd.DataFrame,
    *,
    energy_tolerance: float = 1.0e-12,
) -> pd.DataFrame:
    """Summarize each of the sixty rollout evaluations."""
    rows: list[dict[str, Any]] = []

    grouped = joined.groupby(
        [
            "support_level",
            "model_seed",
            "shell",
        ],
        sort=True,
        dropna=False,
    )

    for (
        support_level,
        model_seed,
        shell,
    ), group in grouped:
        final_error = group["model_relative_l2_final"].to_numpy(dtype=np.float64)

        temporal_mean = group["model_relative_l2_mean"].to_numpy(dtype=np.float64)

        temporal_maximum = group["model_relative_l2_max"].to_numpy(dtype=np.float64)

        persistence = group["persistence_relative_l2_final"].to_numpy(dtype=np.float64)

        energy_increase = group["prediction_max_energy_increase"].to_numpy(
            dtype=np.float64
        )

        rows.append(
            {
                "support_level": support_level,
                "model_seed": int(model_seed),
                "shell": shell,
                "n_trajectories": int(len(group)),
                "final_error_mean": float(np.mean(final_error)),
                "final_error_median": float(np.median(final_error)),
                "final_error_q95": _quantile(
                    final_error,
                    0.95,
                ),
                "final_error_max": float(np.max(final_error)),
                "time_mean_error_mean": float(np.mean(temporal_mean)),
                "time_mean_error_median": float(np.median(temporal_mean)),
                "time_mean_error_q95": _quantile(
                    temporal_mean,
                    0.95,
                ),
                "max_over_time_error_mean": float(np.mean(temporal_maximum)),
                "max_over_time_error_median": float(np.median(temporal_maximum)),
                "max_over_time_error_q95": _quantile(
                    temporal_maximum,
                    0.95,
                ),
                "fraction_beats_persistence_final": float(
                    np.mean(final_error < persistence)
                ),
                "prediction_energy_violation_fraction": float(
                    np.mean(energy_increase > energy_tolerance)
                ),
                "prediction_max_energy_increase_max": float(np.max(energy_increase)),
            }
        )

    return pd.DataFrame(rows)


def summarize_by_support_shell(
    trajectory_table: pd.DataFrame,
    *,
    energy_tolerance: float = 1.0e-12,
) -> pd.DataFrame:
    """Summarize seed-averaged errors for each support-shell cell."""
    rows: list[dict[str, Any]] = []

    grouped = trajectory_table.groupby(
        [
            "support_level",
            "shell",
        ],
        sort=True,
        dropna=False,
    )

    for (
        support_level,
        shell,
    ), group in grouped:
        final_error = group["model_relative_l2_final_seed_mean"].to_numpy(
            dtype=np.float64
        )

        temporal_mean = group["model_relative_l2_mean_seed_mean"].to_numpy(
            dtype=np.float64
        )

        temporal_maximum = group["model_relative_l2_max_seed_mean"].to_numpy(
            dtype=np.float64
        )

        distance = group[PRIMARY_DISTANCE_COLUMN].to_numpy(dtype=np.float64)

        persistence_ratio = group["model_to_persistence_final_ratio"].to_numpy(
            dtype=np.float64
        )

        energy_increase = group["prediction_max_energy_increase_seed_max"].to_numpy(
            dtype=np.float64
        )

        energy_error = group["prediction_energy_final_abs_error"].to_numpy(
            dtype=np.float64
        )

        rows.append(
            {
                "support_level": support_level,
                "shell": shell,
                "n_trajectories": int(len(group)),
                "n_model_seeds": int(group["n_model_seeds"].iloc[0]),
                "final_error_mean": float(np.mean(final_error)),
                "final_error_std_across_trajectories": float(
                    np.std(
                        final_error,
                        ddof=1,
                    )
                ),
                "final_error_median": float(np.median(final_error)),
                "final_error_q25": _quantile(
                    final_error,
                    0.25,
                ),
                "final_error_q75": _quantile(
                    final_error,
                    0.75,
                ),
                "final_error_q95": _quantile(
                    final_error,
                    0.95,
                ),
                "final_error_max": float(np.max(final_error)),
                "final_error_seed_std_mean": float(
                    group["model_relative_l2_final_seed_std"].mean()
                ),
                "time_mean_error_mean": float(np.mean(temporal_mean)),
                "time_mean_error_median": float(np.median(temporal_mean)),
                "time_mean_error_q95": _quantile(
                    temporal_mean,
                    0.95,
                ),
                "max_over_time_error_mean": float(np.mean(temporal_maximum)),
                "max_over_time_error_median": float(np.median(temporal_maximum)),
                "max_over_time_error_q95": _quantile(
                    temporal_maximum,
                    0.95,
                ),
                "distance_mean": float(np.mean(distance)),
                "distance_median": float(np.median(distance)),
                "distance_q25": _quantile(
                    distance,
                    0.25,
                ),
                "distance_q75": _quantile(
                    distance,
                    0.75,
                ),
                "distance_q95": _quantile(
                    distance,
                    0.95,
                ),
                "distance_max": float(np.max(distance)),
                "model_to_persistence_ratio_mean": float(np.mean(persistence_ratio)),
                "model_to_persistence_ratio_median": float(
                    np.median(persistence_ratio)
                ),
                "model_to_persistence_ratio_q95": _quantile(
                    persistence_ratio,
                    0.95,
                ),
                "fraction_beats_persistence_final": float(
                    group["model_beats_persistence_final"].mean()
                ),
                "prediction_energy_violation_fraction": float(
                    np.mean(energy_increase > energy_tolerance)
                ),
                "prediction_max_energy_increase_max": float(np.max(energy_increase)),
                "prediction_energy_final_abs_error_mean": float(np.mean(energy_error)),
                "prediction_energy_final_abs_error_median": float(
                    np.median(energy_error)
                ),
                "prediction_energy_final_abs_error_q95": _quantile(
                    energy_error,
                    0.95,
                ),
            }
        )

    return pd.DataFrame(rows)


def adjacent_support_comparisons(
    trajectory_table: pd.DataFrame,
    *,
    support_levels: Sequence[str] = (DEFAULT_SUPPORT_LEVELS),
    shells: Sequence[str] = DEFAULT_SHELLS,
    error_floor: float = 1.0e-12,
) -> pd.DataFrame:
    """Build paired trajectory comparisons between adjacent supports."""
    rows: list[dict[str, Any]] = []

    for shell in shells:
        shell_table = trajectory_table.loc[trajectory_table["shell"] == shell]

        error_pivot = shell_table.pivot(
            index="trajectory_index",
            columns="support_level",
            values=("model_relative_l2_final_seed_mean"),
        )

        distance_pivot = shell_table.pivot(
            index="trajectory_index",
            columns="support_level",
            values=PRIMARY_DISTANCE_COLUMN,
        )

        for previous, current in zip(
            support_levels[:-1],
            support_levels[1:],
            strict=True,
        ):
            previous_error = error_pivot[previous].to_numpy(dtype=np.float64)

            current_error = error_pivot[current].to_numpy(dtype=np.float64)

            error_ratio = (current_error + error_floor) / (previous_error + error_floor)

            log10_ratio = np.log10(error_ratio)

            previous_distance = distance_pivot[previous].to_numpy(dtype=np.float64)

            current_distance = distance_pivot[current].to_numpy(dtype=np.float64)

            distance_change = current_distance - previous_distance

            rows.append(
                {
                    "shell": shell,
                    "previous_support": previous,
                    "current_support": current,
                    "n_trajectories": int(error_ratio.size),
                    "previous_final_error_mean": float(np.mean(previous_error)),
                    "current_final_error_mean": float(np.mean(current_error)),
                    "fraction_error_decreased": float(
                        np.mean(current_error < previous_error)
                    ),
                    "median_error_ratio": float(np.median(error_ratio)),
                    "geometric_mean_error_ratio": float(10.0 ** np.mean(log10_ratio)),
                    "mean_log10_error_ratio": float(np.mean(log10_ratio)),
                    "previous_distance_median": float(np.median(previous_distance)),
                    "current_distance_median": float(np.median(current_distance)),
                    "fraction_distance_decreased": float(
                        np.mean(distance_change < 0.0)
                    ),
                    "median_distance_change": float(np.median(distance_change)),
                }
            )

    return pd.DataFrame(rows)


def summarize_distance_error_correlations(
    trajectory_table: pd.DataFrame,
    *,
    group_columns: Sequence[str],
) -> pd.DataFrame:
    """Compute frozen-distance correlations with three rollout errors."""
    rows: list[dict[str, Any]] = []

    grouped = trajectory_table.groupby(
        list(group_columns),
        sort=True,
        dropna=False,
    )

    for raw_key, group in grouped:
        key = raw_key if isinstance(raw_key, tuple) else (raw_key,)

        row = dict(
            zip(
                group_columns,
                key,
                strict=True,
            )
        )

        distance = group[PRIMARY_DISTANCE_COLUMN].to_numpy(dtype=np.float64)

        row.update(
            {
                "n": int(len(group)),
                "spearman_final_error": (
                    spearman_correlation(
                        distance,
                        group["model_relative_l2_final_seed_mean"].to_numpy(
                            dtype=np.float64
                        ),
                    )
                ),
                "spearman_time_mean_error": (
                    spearman_correlation(
                        distance,
                        group["model_relative_l2_mean_seed_mean"].to_numpy(
                            dtype=np.float64
                        ),
                    )
                ),
                "spearman_max_over_time_error": (
                    spearman_correlation(
                        distance,
                        group["model_relative_l2_max_seed_mean"].to_numpy(
                            dtype=np.float64
                        ),
                    )
                ),
            }
        )

        rows.append(row)

    return pd.DataFrame(rows)


def pivot_support_shell_matrix(
    summary: pd.DataFrame,
    *,
    value_column: str,
    support_levels: Sequence[str] = (DEFAULT_SUPPORT_LEVELS),
    shells: Sequence[str] = DEFAULT_SHELLS,
) -> pd.DataFrame:
    """Pivot one support-shell summary quantity into matrix form."""
    matrix = summary.pivot(
        index="support_level",
        columns="shell",
        values=value_column,
    )

    return matrix.loc[
        list(support_levels),
        list(shells),
    ]
