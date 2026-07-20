"""Audit formal Allen--Cahn shells and score frozen support distances."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from phaseops.analysis._support_ladder_commands import emit as _emit
from phaseops.analysis.formal_ladder import (
    RandomFourierDomain,
    load_frozen_support_metric,
)
from phaseops.analysis.support_geometry import (
    build_initial_condition_feature_table,
    fit_empirical_support_model,
    score_feature_table_against_support,
)
from phaseops.data.generate import (
    TrajectoryDataset,
    summarize_dataset,
)
from phaseops.data.storage import (
    load_trajectory_dataset,
)
from phaseops.paths import DEFAULT_PATHS

ANALYSIS_ROOT = (
    DEFAULT_PATHS.results_root / "support_geometry/allen_cahn/support_ladder/geometry"
)


FROZEN_METRIC_PATH = (
    DEFAULT_PATHS.results_root
    / "support_geometry/allen_cahn/metric_selection/frozen_metric_spec.json"
)


SUPPORT_PATHS: dict[str, Path] = {
    "s0": DEFAULT_PATHS.artifacts_root
    / "datasets/allen_cahn/reported/mixture_large.npz",
    "s1": DEFAULT_PATHS.artifacts_root
    / "datasets/allen_cahn/support_ladder/support_s1.npz",
    "s2": DEFAULT_PATHS.artifacts_root
    / "datasets/allen_cahn/support_ladder/support_s2.npz",
    "s3": DEFAULT_PATHS.artifacts_root
    / "datasets/allen_cahn/support_ladder/support_s3.npz",
}


SHELL_PATHS: dict[str, Path] = {
    name: DEFAULT_PATHS.artifacts_root
    / "datasets/allen_cahn/support_ladder/shells"
    / f"shell_{name}.npz"
    for name in (
        "a0",
        "a1",
        "a2",
        "a3",
        "a4",
    )
}


THETA: dict[
    str,
    RandomFourierDomain,
] = {
    "s0": RandomFourierDomain(
        min_mode=(1, 4),
        max_mode=(8, 18),
        spectral_decay=(0.8, 2.0),
    ),
    "s1": RandomFourierDomain(
        min_mode=(1, 6),
        max_mode=(8, 22),
        spectral_decay=(0.6, 2.0),
    ),
    "s2": RandomFourierDomain(
        min_mode=(1, 10),
        max_mode=(8, 30),
        spectral_decay=(0.4, 2.0),
    ),
    "s3": RandomFourierDomain(
        min_mode=(1, 16),
        max_mode=(8, 36),
        spectral_decay=(0.2, 2.0),
    ),
    "s4": RandomFourierDomain(
        min_mode=(1, 22),
        max_mode=(8, 44),
        spectral_decay=(0.0, 2.0),
    ),
}


SHELL_DOMAINS = {
    "a0": (
        THETA["s0"],
        None,
    ),
    "a1": (
        THETA["s1"],
        THETA["s0"],
    ),
    "a2": (
        THETA["s2"],
        THETA["s1"],
    ),
    "a3": (
        THETA["s3"],
        THETA["s2"],
    ),
    "a4": (
        THETA["s4"],
        THETA["s3"],
    ),
}


def trajectory_metadata(
    dataset: TrajectoryDataset,
) -> list[dict[str, Any]]:
    metadata = dataset.metadata.get("trajectory_metadata")

    if not isinstance(
        metadata,
        list,
    ):
        raise ValueError("Dataset is missing trajectory metadata.")

    if len(metadata) != dataset.n_trajectories:
        raise ValueError("Trajectory metadata length is inconsistent.")

    return metadata


def validate_shell(
    shell_name: str,
    dataset: TrajectoryDataset,
) -> dict[str, Any]:
    if dataset.n_trajectories != 128:
        raise ValueError(f"{shell_name} must contain 128 trajectories.")

    outer, excluded = SHELL_DOMAINS[shell_name]

    attempts: list[int] = []

    for item in trajectory_metadata(dataset):
        initial_condition = item["initial_condition"]

        if initial_condition["kind"] != "random_fourier":
            raise ValueError(f"{shell_name} contains a non-Fourier IC.")

        parameters = initial_condition["parameters"]

        if parameters.get("shell_name") != shell_name:
            raise ValueError(f"{shell_name} contains an incorrect shell label.")

        if not outer.contains_parameters(parameters):
            raise ValueError(
                f"{shell_name} contains a sample outside " "its outer domain."
            )

        if excluded is not None and excluded.contains_parameters(parameters):
            raise ValueError(
                f"{shell_name} contains a sample inside " "its excluded inner domain."
            )

        attempts.append(
            int(
                parameters.get(
                    "sampling_attempts",
                    1,
                )
            )
        )

    diagnostics = summarize_dataset(dataset)

    if not diagnostics["finite"]:
        raise ValueError(f"{shell_name} contains non-finite solutions.")

    if diagnostics["max_energy_increase"] > 1.0e-10:
        raise ValueError(f"{shell_name} contains a reference energy increase.")

    return {
        "n_trajectories": dataset.n_trajectories,
        "seed": int(dataset.metadata["seed"]),
        "max_sampling_attempts_realized": int(np.max(attempts)),
        "mean_sampling_attempts": float(np.mean(attempts)),
        "reference_diagnostics": diagnostics,
    }


def build_feature_table(
    dataset: TrajectoryDataset,
    *,
    dataset_name: str,
    split_name: str,
    indices: np.ndarray,
    cutoff: int,
) -> pd.DataFrame:
    return build_initial_condition_feature_table(
        dataset,
        indices=indices,
        dataset_name=dataset_name,
        split_name=split_name,
        high_frequency_cutoff=cutoff,
    )


def summarize_distances(
    table: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    grouped = table.groupby(
        [
            "shell",
            "support_level",
        ],
        sort=True,
    )

    for (
        shell,
        support_level,
    ), group in grouped:
        values = group["support_distance_knn_mean"].to_numpy(dtype=np.float64)

        rows.append(
            {
                "shell": shell,
                "support_level": support_level,
                "n": int(values.size),
                "distance_mean": float(np.mean(values)),
                "distance_median": float(np.median(values)),
                "distance_q25": float(
                    np.quantile(
                        values,
                        0.25,
                    )
                ),
                "distance_q75": float(
                    np.quantile(
                        values,
                        0.75,
                    )
                ),
                "distance_q95": float(
                    np.quantile(
                        values,
                        0.95,
                    )
                ),
                "distance_max": float(np.max(values)),
            }
        )

    return pd.DataFrame(rows)


def build_transition_table(
    distance_table: pd.DataFrame,
) -> pd.DataFrame:
    pivot = distance_table.pivot(
        index=[
            "shell",
            "trajectory_index",
        ],
        columns="support_level",
        values="support_distance_knn_mean",
    )

    expected_columns = [
        "s0",
        "s1",
        "s2",
        "s3",
    ]

    missing = [column for column in expected_columns if column not in pivot.columns]

    if missing:
        raise ValueError("Distance table is missing supports: " + ", ".join(missing))

    rows: list[dict[str, Any]] = []

    for shell_name, shell_frame in pivot.groupby(
        level="shell",
        sort=True,
    ):
        shell_values = shell_frame[expected_columns]

        pointwise_monotone = np.all(
            np.diff(
                shell_values.to_numpy(dtype=np.float64),
                axis=1,
            )
            <= 0.0,
            axis=1,
        )

        for previous, current in zip(
            expected_columns[:-1],
            expected_columns[1:],
            strict=True,
        ):
            delta = (shell_values[current] - shell_values[previous]).to_numpy(
                dtype=np.float64
            )

            rows.append(
                {
                    "shell": shell_name,
                    "previous_support": previous,
                    "current_support": current,
                    "n": int(delta.size),
                    "fraction_distance_decreased": float(np.mean(delta < 0.0)),
                    "fraction_distance_nonincreased": float(np.mean(delta <= 0.0)),
                    "median_distance_change": float(np.median(delta)),
                    "mean_distance_change": float(np.mean(delta)),
                    "pointwise_monotone_fraction_s0_to_s3": float(
                        np.mean(pointwise_monotone)
                    ),
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    metric = load_frozen_support_metric(FROZEN_METRIC_PATH)

    ANALYSIS_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    supports = {
        name: load_trajectory_dataset(path) for name, path in SUPPORT_PATHS.items()
    }

    shells = {name: load_trajectory_dataset(path) for name, path in SHELL_PATHS.items()}

    training_seed_set = set(
        int(value) for dataset in supports.values() for value in dataset.seeds
    )

    seen_shell_seeds: set[int] = set()
    shell_audit: dict[str, Any] = {}

    for shell_name, dataset in shells.items():
        shell_seeds = set(int(value) for value in dataset.seeds)

        overlap_training = shell_seeds & training_seed_set

        overlap_shells = shell_seeds & seen_shell_seeds

        if overlap_training:
            raise ValueError(f"{shell_name} reuses a training trajectory seed.")

        if overlap_shells:
            raise ValueError(f"{shell_name} shares a seed with another shell.")

        seen_shell_seeds.update(shell_seeds)

        shell_audit[shell_name] = validate_shell(
            shell_name,
            dataset,
        )

    shell_feature_tables = {
        shell_name: build_feature_table(
            dataset,
            dataset_name=f"formal_shell_{shell_name}",
            split_name="all",
            indices=np.arange(
                dataset.n_trajectories,
                dtype=np.int64,
            ),
            cutoff=metric.high_frequency_cutoff,
        )
        for shell_name, dataset in shells.items()
    }

    shell_features = pd.concat(
        shell_feature_tables.values(),
        ignore_index=True,
    )

    shell_features.to_csv(
        ANALYSIS_ROOT / "shell_features.csv",
        index=False,
    )

    support_models = {}

    for support_level, dataset in supports.items():
        training_features = build_feature_table(
            dataset,
            dataset_name=(f"formal_support_{support_level}"),
            split_name="train",
            indices=dataset.splits.train,
            cutoff=metric.high_frequency_cutoff,
        )

        fourier_training = training_features.loc[
            training_features["ic_kind"] == "random_fourier"
        ].copy()

        support_models[support_level] = fit_empirical_support_model(
            fourier_training,
            geometry=metric.geometry,
            name=(f"formal_{support_level}_" "random_fourier"),
            calibration_quantile=0.95,
            k_neighbors=metric.k_neighbors,
        )

    scored_frames: list[pd.DataFrame] = []

    for shell_name, query_table in shell_feature_tables.items():
        for (
            support_level,
            support_model,
        ) in support_models.items():
            scored = score_feature_table_against_support(
                query_table,
                support_model=support_model,
            )

            scored["shell"] = shell_name
            scored["support_level"] = support_level

            scored_frames.append(scored)

    distance_table = pd.concat(
        scored_frames,
        ignore_index=True,
    )

    expected_rows = len(shells) * 128 * len(supports)

    if len(distance_table) != expected_rows:
        raise ValueError(
            "Unexpected shell-distance row count: "
            f"{len(distance_table)} != {expected_rows}."
        )

    if not np.isfinite(distance_table["support_distance_knn_mean"]).all():
        raise ValueError("Frozen shell distances contain non-finite values.")

    distance_table.to_csv(
        ANALYSIS_ROOT / "shell_support_distances.csv",
        index=False,
    )

    distance_summary = summarize_distances(distance_table)

    distance_summary.to_csv(
        ANALYSIS_ROOT / "shell_distance_summary.csv",
        index=False,
    )

    transitions = build_transition_table(distance_table)

    transitions.to_csv(
        ANALYSIS_ROOT / "shell_distance_transitions.csv",
        index=False,
    )

    median_matrix = distance_summary.pivot(
        index="shell",
        columns="support_level",
        values="distance_median",
    ).loc[
        [
            "a0",
            "a1",
            "a2",
            "a3",
            "a4",
        ],
        [
            "s0",
            "s1",
            "s2",
            "s3",
        ],
    ]

    median_monotone = {
        shell_name: bool(
            np.all(
                np.diff(median_matrix.loc[shell_name].to_numpy(dtype=np.float64)) <= 0.0
            )
        )
        for shell_name in median_matrix.index
    }

    audit = {
        "analysis": "support_shell_audit",
        "status": "complete",
        "frozen_candidate_key": (metric.candidate_key),
        "geometry_name": (metric.geometry.name),
        "geometry_refitted": False,
        "high_frequency_cutoff": (metric.high_frequency_cutoff),
        "k_neighbors": metric.k_neighbors,
        "n_shells": len(shells),
        "n_trajectories_per_shell": 128,
        "n_shell_trajectories": int(len(shell_features)),
        "n_scored_rows": int(len(distance_table)),
        "shell_audit": shell_audit,
        "median_distance_monotone_by_shell": (median_monotone),
        "all_shell_medians_monotone": bool(all(median_monotone.values())),
        "median_distance_matrix": {
            shell_name: {
                support_level: float(
                    median_matrix.loc[
                        shell_name,
                        support_level,
                    ]
                )
                for support_level in median_matrix.columns
            }
            for shell_name in median_matrix.index
        },
    }

    ANALYSIS_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = ANALYSIS_ROOT / "shell_audit.json"

    output_path.write_text(
        json.dumps(
            audit,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    _emit()
    _emit("=" * 88)
    _emit("Allen--Cahn formal shell and " "frozen-distance audit complete")
    _emit("=" * 88)
    _emit(f"Shell trajectories: {len(shell_features)}")
    _emit(f"Scored rows:        {len(distance_table)}")
    _emit()
    _emit("Median frozen support distance:")
    _emit(median_matrix.to_string(float_format=lambda value: (f"{value:.6f}")))
    _emit()
    _emit("All shell medians monotone: " f"{audit['all_shell_medians_monotone']}")
    _emit(f"Audit: {output_path}")


if __name__ == "__main__":
    main()
