"""File-writing workflows for the Allen--Cahn support-ladder analysis."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from phaseops.analysis.support_geometry import (
    build_initial_condition_feature_table,
    fit_empirical_support_model,
    score_feature_table_against_support,
)
from phaseops.analysis.support_ladder.adjusted_breakpoints import (
    summarize_shell_adjusted_breakpoints,
)
from phaseops.analysis.support_ladder.bootstrap import (
    bootstrap_selected_adjusted_breakpoints,
)
from phaseops.analysis.support_ladder.breakpoints import (
    summarize_support_ladder_breakpoints,
)
from phaseops.analysis.support_ladder.definitions import (
    RandomFourierDomain,
    load_frozen_support_metric,
)
from phaseops.analysis.support_ladder.reliability import (
    bootstrap_shell_controlled_correlations,
    compare_reliability_models,
    paired_support_bootstrap,
)
from phaseops.analysis.support_ladder.results import (
    adjacent_support_comparisons,
    aggregate_rollouts_by_trajectory,
    join_rollouts_with_distances,
    load_support_ladder_distances,
    load_support_ladder_rollouts,
    pivot_support_shell_matrix,
    summarize_by_support_seed_shell,
    summarize_by_support_shell,
    summarize_distance_error_correlations,
)
from phaseops.analysis.support_ladder.schema import SHELLS, SUPPORT_LEVELS
from phaseops.analysis.support_ladder.synthesis import (
    QUALIFIED_THRESHOLDS,
    STRONG_THRESHOLDS,
    synthesize_breakpoint_evidence,
)
from phaseops.data.generate import (
    TrajectoryDataset,
    summarize_dataset,
)
from phaseops.data.storage import (
    load_trajectory_dataset,
)
from phaseops.paths import DEFAULT_PATHS
from phaseops.serialization import dataframe_records

SUPPORT_LADDER_ROOT = (
    DEFAULT_PATHS.results_root / "support_geometry/allen_cahn/support_ladder"
)

ANALYSIS_ROOT = SUPPORT_LADDER_ROOT / "geometry"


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

FOURIER_DOMAINS: dict[str, dict[str, tuple[float, float]]] = {
    "s0": {
        "min_mode": (1, 4),
        "max_mode": (8, 18),
        "spectral_decay": (0.8, 2.0),
    },
    "s1": {
        "min_mode": (1, 6),
        "max_mode": (8, 22),
        "spectral_decay": (0.6, 2.0),
    },
    "s2": {
        "min_mode": (1, 10),
        "max_mode": (8, 30),
        "spectral_decay": (0.4, 2.0),
    },
    "s3": {
        "min_mode": (1, 16),
        "max_mode": (8, 36),
        "spectral_decay": (0.2, 2.0),
    },
}

SUPPORT_AUDIT_PATH = ANALYSIS_ROOT / "support_level_audit.json"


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


def _initial_condition_kinds(dataset: TrajectoryDataset) -> list[str]:
    return [
        str(item["initial_condition"]["kind"]) for item in trajectory_metadata(dataset)
    ]


def _parameters_inside_domain(
    parameters: dict[str, Any],
    domain: dict[str, tuple[float, float]],
) -> bool:
    for name, bounds in domain.items():
        value = float(parameters[name])
        if not bounds[0] <= value <= bounds[1]:
            return False
    return int(parameters["min_mode"]) <= int(parameters["max_mode"])


def _validate_nested_domains() -> None:
    levels = ("s0", "s1", "s2", "s3")
    for inner_name, outer_name in zip(levels[:-1], levels[1:], strict=True):
        inner = FOURIER_DOMAINS[inner_name]
        outer = FOURIER_DOMAINS[outer_name]
        for parameter_name in inner:
            inner_low, inner_high = inner[parameter_name]
            outer_low, outer_high = outer[parameter_name]
            if not (outer_low <= inner_low and inner_high <= outer_high):
                raise ValueError(
                    f"{inner_name} is not nested inside "
                    f"{outer_name} for {parameter_name}."
                )


def _verify_matched_arrays(
    reference: TrajectoryDataset,
    candidate: TrajectoryDataset,
    *,
    candidate_name: str,
) -> None:
    if reference.trajectories.shape != candidate.trajectories.shape:
        raise ValueError(f"{candidate_name} has an inconsistent trajectory shape.")

    np.testing.assert_array_equal(reference.x, candidate.x)
    np.testing.assert_array_equal(reference.t, candidate.t)
    np.testing.assert_array_equal(reference.epsilons, candidate.epsilons)
    np.testing.assert_array_equal(reference.mobilities, candidate.mobilities)
    np.testing.assert_array_equal(reference.seeds, candidate.seeds)
    np.testing.assert_array_equal(reference.splits.train, candidate.splits.train)
    np.testing.assert_array_equal(reference.splits.val, candidate.splits.val)
    np.testing.assert_array_equal(reference.splits.test, candidate.splits.test)


def _realized_fourier_ranges(
    dataset: TrajectoryDataset,
) -> dict[str, list[float]]:
    values: dict[str, list[float]] = {
        "min_mode": [],
        "max_mode": [],
        "spectral_decay": [],
    }
    for item in trajectory_metadata(dataset):
        initial_condition = item["initial_condition"]
        if initial_condition["kind"] != "random_fourier":
            continue
        parameters = initial_condition["parameters"]
        for name in values:
            values[name].append(float(parameters[name]))

    return {
        name: [float(np.min(entries)), float(np.max(entries))]
        for name, entries in values.items()
    }


def audit_supports() -> Path:
    """Audit the matched support-level datasets and return the audit path."""
    _validate_nested_domains()
    datasets = {
        name: load_trajectory_dataset(path) for name, path in SUPPORT_PATHS.items()
    }
    reference = datasets["s0"]
    reference_kinds = np.asarray(_initial_condition_kinds(reference), dtype=object)
    non_fourier_mask = reference_kinds != "random_fourier"
    summary: dict[str, Any] = {
        "analysis": "support_level_audit",
        "status": "complete",
        "support_levels": {},
    }

    for name, dataset in datasets.items():
        if not np.isfinite(dataset.trajectories).all():
            raise ValueError(f"{name} contains non-finite trajectory values.")
        kinds = np.asarray(_initial_condition_kinds(dataset), dtype=object)
        if not np.array_equal(kinds, reference_kinds):
            raise ValueError(
                f"{name} does not preserve the matched IC-family sequence."
            )
        _verify_matched_arrays(reference, dataset, candidate_name=name)

        for item in trajectory_metadata(dataset):
            initial_condition = item["initial_condition"]
            if initial_condition["kind"] == "random_fourier" and not (
                _parameters_inside_domain(
                    initial_condition["parameters"],
                    FOURIER_DOMAINS[name],
                )
            ):
                raise ValueError(
                    f"{name} contains a random-Fourier sample outside its "
                    "declared domain."
                )

        non_fourier_max_difference = float(
            np.max(
                np.abs(
                    dataset.trajectories[non_fourier_mask]
                    - reference.trajectories[non_fourier_mask]
                )
            )
        )
        if non_fourier_max_difference > 1.0e-14:
            raise ValueError(
                f"{name} changed a non-random-Fourier trajectory; maximum difference "
                f"is {non_fourier_max_difference:.3e}."
            )

        family_counts = Counter(kinds.tolist())
        summary["support_levels"][name] = {
            "dataset_path": str(SUPPORT_PATHS[name]),
            "n_trajectories": dataset.n_trajectories,
            "n_train": int(dataset.splits.train.size),
            "n_validation": int(dataset.splits.val.size),
            "n_test": int(dataset.splits.test.size),
            "family_counts": {
                str(key): int(value) for key, value in sorted(family_counts.items())
            },
            "declared_fourier_domain": {
                parameter_name: list(bounds)
                for parameter_name, bounds in FOURIER_DOMAINS[name].items()
            },
            "realized_fourier_ranges": _realized_fourier_ranges(dataset),
            "non_fourier_max_abs_difference_vs_s0": non_fourier_max_difference,
        }

    SUPPORT_AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUPPORT_AUDIT_PATH.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return SUPPORT_AUDIT_PATH


def audit_shells() -> Path:
    """Audit shell datasets, score support distances, and return the audit path."""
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

    return output_path


def aggregate_rollouts() -> Path:
    """Aggregate all support-ladder rollout tables and return the summary path."""
    rollout_root = DEFAULT_PATHS.artifacts_root / "rollouts/support_ladder/allen_cahn"
    distance_path = ANALYSIS_ROOT / "shell_support_distances.csv"
    output_dir = SUPPORT_LADDER_ROOT / "rollouts"
    output_dir.mkdir(parents=True, exist_ok=True)

    rollouts = load_support_ladder_rollouts(rollout_root)
    distances = load_support_ladder_distances(distance_path)
    joined = join_rollouts_with_distances(rollouts, distances)
    trajectories = aggregate_rollouts_by_trajectory(joined)
    seed_summary = summarize_by_support_seed_shell(joined)
    support_shell_summary = summarize_by_support_shell(trajectories)
    comparisons = adjacent_support_comparisons(trajectories)
    correlations_by_support = summarize_distance_error_correlations(
        trajectories,
        group_columns=("support_level",),
    )
    correlations_by_support_shell = summarize_distance_error_correlations(
        trajectories,
        group_columns=("support_level", "shell"),
    )

    tables = {
        "support_ladder_rollouts_by_seed.csv": joined,
        "support_ladder_rollouts_by_trajectory.csv": trajectories,
        "summary_by_support_seed_shell.csv": seed_summary,
        "summary_by_support_shell.csv": support_shell_summary,
        "adjacent_support_comparisons.csv": comparisons,
        "distance_error_correlations_by_support.csv": correlations_by_support,
        "distance_error_correlations_by_support_shell.csv": (
            correlations_by_support_shell
        ),
    }
    for filename, table in tables.items():
        table.to_csv(output_dir / filename, index=False)

    matrix_columns = {
        "final_error_mean": "final_error_mean_matrix.csv",
        "final_error_median": "final_error_median_matrix.csv",
        "final_error_q95": "final_error_q95_matrix.csv",
        "time_mean_error_mean": "time_mean_error_matrix.csv",
        "max_over_time_error_mean": "max_over_time_error_matrix.csv",
        "distance_median": "distance_median_matrix.csv",
        "prediction_energy_final_abs_error_mean": "energy_final_abs_error_matrix.csv",
    }
    for value_column, filename in matrix_columns.items():
        pivot_support_shell_matrix(
            support_shell_summary,
            value_column=value_column,
        ).to_csv(output_dir / filename)

    best_final_rows = (
        support_shell_summary.loc[
            support_shell_summary.groupby("shell")["final_error_mean"].idxmin()
        ]
        .sort_values("shell")
        .reset_index(drop=True)
    )
    best_time_mean_rows = (
        support_shell_summary.loc[
            support_shell_summary.groupby("shell")["time_mean_error_mean"].idxmin()
        ]
        .sort_values("shell")
        .reset_index(drop=True)
    )
    summary = {
        "analysis": "support_ladder_rollout_aggregation",
        "status": "complete",
        "n_rollout_seed_rows": int(len(joined)),
        "n_seed_averaged_trajectory_rows": int(len(trajectories)),
        "n_support_seed_shell_groups": int(len(seed_summary)),
        "n_support_shell_groups": int(len(support_shell_summary)),
        "n_adjacent_comparisons": int(len(comparisons)),
        "support_levels": list(SUPPORT_LEVELS),
        "shells": list(SHELLS),
        "primary_distance": "support_distance_knn_mean",
        "best_support_by_shell_final_error": dataframe_records(
            best_final_rows[
                [
                    "shell",
                    "support_level",
                    "final_error_mean",
                    "final_error_median",
                    "final_error_q95",
                    "distance_median",
                ]
            ]
        ),
        "best_support_by_shell_time_mean_error": dataframe_records(
            best_time_mean_rows[
                [
                    "shell",
                    "support_level",
                    "time_mean_error_mean",
                    "time_mean_error_q95",
                    "distance_median",
                ]
            ]
        ),
        "distance_error_correlations_by_support": dataframe_records(
            correlations_by_support
        ),
        "selection_status": (
            "Formal error and frozen-distance tables created; inferential "
            "reliability analysis not yet fitted."
        ),
    }
    summary_path = output_dir / "support_ladder_rollout_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary_path


def run_reliability_analysis(
    *,
    n_paired_bootstrap: int = 5000,
    n_correlation_bootstrap: int = 2000,
    n_splits: int = 5,
    seed: int = 20260719,
) -> Path:
    """Run support-ladder reliability models and return the summary path."""
    input_path = (
        SUPPORT_LADDER_ROOT / "rollouts/support_ladder_rollouts_by_trajectory.csv"
    )
    output_dir = SUPPORT_LADDER_ROOT / "reliability"
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectories = pd.read_csv(input_path, low_memory=False)

    model_summary, coefficients = compare_reliability_models(
        trajectories,
        n_splits=n_splits,
        seed=seed,
    )
    paired = paired_support_bootstrap(
        trajectories,
        n_bootstrap=n_paired_bootstrap,
        seed=seed + 1,
    )
    correlations = bootstrap_shell_controlled_correlations(
        trajectories,
        n_bootstrap=n_correlation_bootstrap,
        seed=seed + 2,
    )
    model_summary.to_csv(output_dir / "reliability_model_comparison.csv", index=False)
    coefficients.to_csv(output_dir / "reliability_model_coefficients.csv", index=False)
    paired.to_csv(output_dir / "paired_support_bootstrap.csv", index=False)
    correlations.to_csv(output_dir / "shell_controlled_correlations.csv", index=False)

    best_models = (
        model_summary.loc[model_summary.groupby("target")["cv_rmse_log10"].idxmin()]
        .sort_values("target")
        .reset_index(drop=True)
    )
    s2_to_s3 = paired.loc[
        (paired["previous_support"] == "s2") & (paired["current_support"] == "s3")
    ].copy()
    summary = {
        "analysis": "support_ladder_reliability_analysis",
        "status": "complete",
        "n_trajectory_rows": int(len(trajectories)),
        "n_reliability_models": int(len(model_summary)),
        "n_coefficient_rows": int(len(coefficients)),
        "n_paired_bootstrap_rows": int(len(paired)),
        "n_shell_controlled_correlations": int(len(correlations)),
        "best_compare_boundary_models": dataframe_records(best_models),
        "s2_to_s3_paired_results": dataframe_records(s2_to_s3),
        "shell_controlled_correlations": dataframe_records(correlations),
        "selection_status": (
            "Inferential reliability analysis complete; formal breakpoint "
            "analysis remains separate."
        ),
        "uncertainty_scope": (
            "Paired intervals resample shell trajectories after averaging the "
            "three trained model seeds. They quantify trajectory-sampling "
            "uncertainty conditional on the trained three-seed ensemble."
        ),
    }
    summary_path = output_dir / "support_ladder_reliability_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary_path


def run_pooled_breakpoint_analysis(
    *,
    n_splits: int = 5,
    min_segment_size: int = 64,
    seed: int = 20260720,
) -> Path:
    """Run pooled breakpoint comparisons and return the summary path."""
    input_path = (
        SUPPORT_LADDER_ROOT / "rollouts/support_ladder_rollouts_by_trajectory.csv"
    )
    output_dir = SUPPORT_LADDER_ROOT / "breakpoints/pooled"
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectories = pd.read_csv(input_path, low_memory=False)
    comparison = summarize_support_ladder_breakpoints(
        trajectories,
        n_splits=n_splits,
        seed=seed,
        min_segment_size=min_segment_size,
    )
    comparison.to_csv(output_dir / "breakpoint_model_comparison.csv", index=False)
    decision_columns = [
        "support_level",
        "target",
        "primary_curve_shape",
        "preferred_model_cv",
        "preferred_model_bic",
        "cv_rmse_log10_linear",
        "cv_rmse_log10_continuous",
        "cv_rmse_log10_threshold",
        "cv_improvement_continuous_vs_linear",
        "delta_bic_continuous_vs_linear",
        "continuous_breakpoint_distance",
        "continuous_slope_before",
        "continuous_slope_after",
        "continuous_slope_change",
        "threshold_breakpoint_distance",
        "threshold_jump_log10_error",
    ]
    summary = {
        "analysis": "pooled_breakpoint_comparison",
        "status": "complete",
        "analysis_scope": (
            "Seed-averaged trajectory errors from the formal random-Fourier "
            "support ladder."
        ),
        "primary_comparison": (
            "Linear versus continuous segmented log-error reliability curves."
        ),
        "threshold_model_status": "Exploratory secondary comparison only.",
        "n_rows": int(len(comparison)),
        "n_splits": int(n_splits),
        "min_segment_size": int(min_segment_size),
        "seed": int(seed),
        "decisions": dataframe_records(comparison[decision_columns].copy()),
        "selection_rule": (
            "Select the continuous segmented primary curve when it improves "
            "cross-validated RMSE and lowers BIC by at least two points relative "
            "to the linear curve."
        ),
        "bootstrap_status": (
            "Not yet run. Bootstrap only the breakpoint models supported in "
            "this comparison."
        ),
    }
    summary_path = output_dir / "breakpoint_model_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary_path


def run_adjusted_breakpoint_analysis(
    *,
    n_splits: int = 5,
    min_segment_size: int = 64,
    seed: int = 20260721,
) -> Path:
    """Run shell-adjusted breakpoint comparisons and return the summary path."""
    input_path = (
        SUPPORT_LADDER_ROOT / "rollouts/support_ladder_rollouts_by_trajectory.csv"
    )
    output_dir = SUPPORT_LADDER_ROOT / "breakpoints/shell_adjusted"
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectories = pd.read_csv(input_path, low_memory=False)
    comparison = summarize_shell_adjusted_breakpoints(
        trajectories,
        n_splits=n_splits,
        min_segment_size=min_segment_size,
        seed=seed,
    )
    comparison.to_csv(
        output_dir / "shell_adjusted_breakpoint_model_comparison.csv",
        index=False,
    )
    decision_columns = [
        "support_level",
        "target",
        "primary_curve_shape",
        "preferred_model_cv",
        "preferred_model_bic",
        "cv_rmse_log10_linear",
        "cv_rmse_log10_continuous",
        "cv_rmse_log10_threshold",
        "cv_improvement_continuous_vs_linear",
        "delta_bic_continuous_vs_linear",
        "continuous_breakpoint_distance",
        "continuous_slope_before",
        "continuous_slope_after",
        "continuous_slope_change",
        "continuous_n_left",
        "continuous_n_right",
        "threshold_breakpoint_distance",
        "threshold_jump_log10_error",
    ]
    summary = {
        "analysis": "shell_adjusted_breakpoint_comparison",
        "status": "complete",
        "analysis_scope": (
            "Seed-averaged trajectory errors with shell-specific intercepts."
        ),
        "primary_comparison": (
            "Shell-adjusted linear versus continuous segmented reliability curves."
        ),
        "threshold_model_status": "Exploratory secondary comparison only.",
        "folding_strategy": (
            "Five-fold cross-validation stratified independently within each shell."
        ),
        "n_rows": int(len(comparison)),
        "n_splits": int(n_splits),
        "min_segment_size": int(min_segment_size),
        "seed": int(seed),
        "selection_rule": (
            "Select continuous segmentation when it improves cross-validated RMSE "
            "and lowers BIC by at least two points relative to the shell-adjusted "
            "linear curve."
        ),
        "decisions": dataframe_records(comparison[decision_columns].copy()),
        "bootstrap_status": (
            "Not yet run. Bootstrap only combinations that remain segmented after "
            "shell adjustment."
        ),
    }
    summary_path = output_dir / "shell_adjusted_breakpoint_model_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary_path


def run_breakpoint_bootstrap(
    *,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    min_segment_size: int = 64,
    max_breakpoint_candidates: int = 128,
    seed: int = 20260722,
) -> Path:
    """Bootstrap selected shell-adjusted breakpoints and return metadata path."""
    output_dir = SUPPORT_LADDER_ROOT / "breakpoints/bootstrap"
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectories = pd.read_csv(
        SUPPORT_LADDER_ROOT / "rollouts/support_ladder_rollouts_by_trajectory.csv",
        low_memory=False,
    )
    comparison = pd.read_csv(
        SUPPORT_LADDER_ROOT
        / "breakpoints/shell_adjusted/shell_adjusted_breakpoint_model_comparison.csv",
        low_memory=False,
    )
    samples, summary = bootstrap_selected_adjusted_breakpoints(
        trajectories,
        comparison,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        seed=seed,
        min_segment_size=min_segment_size,
        max_breakpoint_candidates=max_breakpoint_candidates,
    )
    samples.to_csv(
        output_dir / "shell_adjusted_breakpoint_bootstrap_samples.csv",
        index=False,
    )
    summary.to_csv(
        output_dir / "shell_adjusted_breakpoint_bootstrap_summary.csv",
        index=False,
    )
    metadata = {
        "analysis": "shell_adjusted_breakpoint_bootstrap",
        "status": "complete",
        "n_selected_combinations": int(len(summary)),
        "n_bootstrap_requested_per_combination": int(n_bootstrap),
        "confidence_level": float(confidence_level),
        "min_segment_size": int(min_segment_size),
        "max_breakpoint_candidates": int(max_breakpoint_candidates),
        "seed": int(seed),
        "selection_scope": (
            "All support-target combinations selected as continuous segmented by "
            "the shell-adjusted breakpoint comparison."
        ),
        "uncertainty_scope": (
            "Trajectories are resampled with replacement within each shell after "
            "averaging the three trained model seeds. Intervals are conditional "
            "on the trained three-seed ensemble."
        ),
        "interpretation_status": (
            "Bootstrap diagnostics generated; robust breakpoints not yet declared."
        ),
        "results": dataframe_records(summary),
    }
    metadata_path = output_dir / "shell_adjusted_breakpoint_bootstrap_summary.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return metadata_path


def synthesize_support_geometry() -> Path:
    """Synthesize support-geometry evidence and return the summary path."""
    rollout_root = SUPPORT_LADDER_ROOT / "rollouts"
    adjusted_root = SUPPORT_LADDER_ROOT / "breakpoints/shell_adjusted"
    bootstrap_root = SUPPORT_LADDER_ROOT / "breakpoints/bootstrap"
    output_dir = SUPPORT_LADDER_ROOT / "synthesis"
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison = pd.read_csv(
        adjusted_root / "shell_adjusted_breakpoint_model_comparison.csv",
        low_memory=False,
    )
    bootstrap = pd.read_csv(
        bootstrap_root / "shell_adjusted_breakpoint_bootstrap_summary.csv",
        low_memory=False,
    )
    final_error_matrix = pd.read_csv(
        rollout_root / "final_error_mean_matrix.csv",
        index_col=0,
    )
    maximum_error_matrix = pd.read_csv(
        rollout_root / "max_over_time_error_matrix.csv",
        index_col=0,
    )
    correlations = pd.read_csv(
        rollout_root / "distance_error_correlations_by_support.csv",
        low_memory=False,
    )
    evidence = synthesize_breakpoint_evidence(comparison, bootstrap)
    evidence.to_csv(output_dir / "breakpoint_evidence_synthesis.csv", index=False)

    best_support_by_shell = []
    for shell in final_error_matrix.columns:
        support = str(final_error_matrix[shell].idxmin())
        best_support_by_shell.append(
            {
                "shell": shell,
                "best_support": support,
                "mean_final_error": float(final_error_matrix.loc[support, shell]),
            }
        )
    outer_shell_reductions = {}
    for shell in ("a3", "a4"):
        original = float(final_error_matrix.loc["s0", shell])
        expanded = float(final_error_matrix.loc["s2", shell])
        outer_shell_reductions[shell] = {
            "s0_mean_final_error": original,
            "s2_mean_final_error": expanded,
            "relative_reduction": float(1.0 - expanded / original),
        }
    selected_columns = [
        "support_level",
        "target",
        "primary_curve_shape",
        "breakpoint_evidence_class",
        "breakpoint_reportable",
        "continuous_breakpoint_distance",
        "breakpoint_distance_median",
        "breakpoint_distance_ci_low",
        "breakpoint_distance_ci_high",
        "bic_support_fraction",
        "flattening_fraction",
        "segment_boundary_contact_fraction",
        "interior_fifteen_percent_fraction",
        "breakpoint_interpretation",
    ]
    summary = {
        "analysis": "support_geometry_synthesis",
        "status": "complete",
        "analysis_status": "Formal Allen--Cahn support-geometry analysis frozen.",
        "classification_status": (
            "Descriptive post-diagnostic evidence tiers, not additional "
            "hypothesis tests."
        ),
        "strong_thresholds": STRONG_THRESHOLDS,
        "qualified_thresholds": QUALIFIED_THRESHOLDS,
        "evidence_class_counts": (
            evidence["breakpoint_evidence_class"].value_counts().sort_index().to_dict()
        ),
        "best_support_by_shell": best_support_by_shell,
        "outer_shell_s0_to_s2_reductions": outer_shell_reductions,
        "final_error_matrix": final_error_matrix.to_dict(orient="index"),
        "maximum_error_matrix": maximum_error_matrix.to_dict(orient="index"),
        "distance_error_correlations": dataframe_records(correlations),
        "breakpoint_evidence": dataframe_records(evidence[selected_columns]),
        "principal_conclusion": (
            "Narrow training support produces a robust shell-adjusted reliability "
            "knee. Broader support removes catastrophic terminal-error behavior "
            "and leaves weaker, target-dependent transient knees. Under the "
            "broadest support, degradation is predominantly gradual."
        ),
        "uncertainty_scope": (
            "Trajectory bootstrap intervals are conditional on the three trained "
            "model seeds after seed averaging."
        ),
    }
    summary_path = output_dir / "support_ladder_synthesis_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary_path
