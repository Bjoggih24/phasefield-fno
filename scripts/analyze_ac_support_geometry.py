"""Build Allen--Cahn IC support geometry and join it to rollout errors.

This script performs Phase 2C of the support-limited generalization study:

1. Extract IC features from the original, wide, ID, epsilon-OOD, and IC-stress
   datasets.
2. Fit original-relative, wide-relative, and common-reference geometries.
3. Score each evaluation IC against original and wide empirical training clouds.
4. Join those support scores to per-trajectory rollout metrics for representative
   original-support and wide-support models.
5. Save raw, joined, and model-seed-aggregated analysis tables.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from phaseops.analysis.ic_diagnostics import (
    DiagnosticMethod,
    collect_ic_metric_rows,
)
from phaseops.analysis.support_geometry import (
    PRIMARY_IC_FEATURE_COLUMNS,
    EmpiricalSupportModel,
    StandardizedFeatureGeometry,
    build_initial_condition_feature_table,
    fit_empirical_support_model,
    fit_standardized_feature_geometry,
)
from phaseops.analysis.support_pipeline import (
    aggregate_rollout_geometry_by_trajectory,
    aggregate_support_scores,
    join_rollout_metrics_with_support_scores,
    score_feature_table_across_supports,
)
from phaseops.data.generate import TrajectoryDataset
from phaseops.data.storage import load_trajectory_dataset

ORIGINAL_DATASET_PATH = Path("results/data/reported/allen_cahn/mixture_large.npz")

WIDE_DATASET_PATH = Path(
    "results/data/training_data_audit/allen_cahn/mixture_wide_ic_512.npz"
)

OOD_EPSILON_HIGH_PATH = Path("results/data/ood/allen_cahn/epsilon_high.npz")

OOD_EPSILON_LOW_PATH = Path("results/data/ood/allen_cahn/epsilon_low.npz")

OOD_INITIAL_CONDITIONS_PATH = Path("results/data/ood/allen_cahn/initial_conditions.npz")


MODEL_EVALUATION_DATASETS: tuple[str, ...] = (
    "id",
    "ood_epsilon_high",
    "ood_epsilon_low",
    "ood_initial_conditions",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/analysis/support_geometry/allen_cahn"),
        help="Root directory for support-geometry analysis outputs.",
    )

    parser.add_argument(
        "--high-frequency-cutoff",
        type=int,
        default=18,
        help="Modes strictly above this cutoff are classified as high frequency.",
    )

    parser.add_argument(
        "--calibration-quantile",
        type=float,
        default=0.95,
        help="Quantile of leave-one-out training distances used for calibration.",
    )

    parser.add_argument(
        "--k-neighbors",
        type=int,
        default=5,
        help="Number of neighbors used by the mean-k-nearest diagnostic.",
    )

    return parser.parse_args()


def require_file(path: Path) -> None:
    """Raise a clear error when a required input file is absent."""
    if not path.is_file():
        raise FileNotFoundError(f"Required file does not exist: {path}")


def require_directory(path: Path) -> None:
    """Raise a clear error when a required rollout root is absent."""
    if not path.is_dir():
        raise FileNotFoundError(f"Required directory does not exist: {path}")


def all_trajectory_indices(dataset: TrajectoryDataset) -> np.ndarray:
    """Return all trajectory indices in stored order."""
    return np.arange(
        dataset.n_trajectories,
        dtype=np.int64,
    )


def make_feature_table(
    dataset: TrajectoryDataset,
    *,
    indices: np.ndarray,
    eval_dataset: str,
    split_name: str,
    high_frequency_cutoff: int,
) -> pd.DataFrame:
    """Build a feature table with the canonical evaluation-set key."""
    table = build_initial_condition_feature_table(
        dataset,
        indices=indices,
        dataset_name=eval_dataset,
        split_name=split_name,
        high_frequency_cutoff=high_frequency_cutoff,
    )

    table.insert(
        0,
        "eval_dataset",
        eval_dataset,
    )

    return table


def array_summary(values: np.ndarray) -> dict[str, float]:
    """Return compact scalar summaries for one distance array."""
    arr = np.asarray(values, dtype=np.float64)

    return {
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "q90": float(np.quantile(arr, 0.90)),
        "q95": float(np.quantile(arr, 0.95)),
        "max": float(np.max(arr)),
    }


def geometry_summary(
    geometry: StandardizedFeatureGeometry,
) -> dict[str, Any]:
    """Convert a fitted feature geometry into JSON-serializable metadata."""
    return {
        "name": geometry.name,
        "feature_columns": list(geometry.feature_columns),
        "dropped_feature_columns": list(geometry.dropped_feature_columns),
        "mean": geometry.mean.tolist(),
        "scale": geometry.scale.tolist(),
        "n_fit_rows": geometry.n_fit_rows,
    }


def support_model_summary(
    model: EmpiricalSupportModel,
) -> dict[str, Any]:
    """Convert an empirical support model into summary metadata."""
    return {
        "name": model.name,
        "geometry": model.geometry.name,
        "n_reference": model.n_reference,
        "k_neighbors": model.k_neighbors,
        "calibration_quantile": model.calibration_quantile,
        "nearest_radius": model.nearest_radius,
        "knn_mean_radius": model.knn_mean_radius,
        "leave_one_out_nearest": array_summary(model.leave_one_out_nearest_distances),
        "leave_one_out_knn_mean": array_summary(model.leave_one_out_knn_mean_distances),
    }


def save_feature_correlations(
    table: pd.DataFrame,
    *,
    name: str,
    output_dir: Path,
) -> None:
    """Save Pearson and Spearman feature-correlation matrices."""
    available_features = [
        column for column in PRIMARY_IC_FEATURE_COLUMNS if column in table.columns
    ]

    feature_table = table[available_features]

    feature_table.corr(method="pearson").to_csv(output_dir / f"{name}_pearson.csv")

    feature_table.corr(method="spearman").to_csv(output_dir / f"{name}_spearman.csv")


def collect_rollout_metrics(
    *,
    method_specs: list[tuple[str, Path, str]],
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Collect per-trajectory rollout metrics for all selected methods."""
    frames: list[pd.DataFrame] = []
    method_training_support: dict[str, str] = {}

    for method_name, method_root, training_support in method_specs:
        require_directory(method_root)

        method_training_support[method_name] = training_support

        diagnostic_method = DiagnosticMethod(
            name=method_name,
            root=method_root,
        )

        for eval_dataset in MODEL_EVALUATION_DATASETS:
            frame = collect_ic_metric_rows(
                method=diagnostic_method,
                equation="allen_cahn",
                eval_dataset=eval_dataset,
            )

            frames.append(frame)

    return (
        pd.concat(frames, ignore_index=True),
        method_training_support,
    )


def main() -> None:
    args = parse_args()

    for path in [
        ORIGINAL_DATASET_PATH,
        WIDE_DATASET_PATH,
        OOD_EPSILON_HIGH_PATH,
        OOD_EPSILON_LOW_PATH,
        OOD_INITIAL_CONDITIONS_PATH,
    ]:
        require_file(path)

    output_dir = args.output_dir
    features_dir = output_dir / "features"
    scores_dir = output_dir / "scores"
    rollouts_dir = output_dir / "rollouts"
    summaries_dir = output_dir / "summaries"
    correlations_dir = output_dir / "feature_correlations"

    for directory in [
        output_dir,
        features_dir,
        scores_dir,
        rollouts_dir,
        summaries_dir,
        correlations_dir,
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    print("Loading Allen--Cahn datasets...")

    original_dataset = load_trajectory_dataset(ORIGINAL_DATASET_PATH)

    wide_dataset = load_trajectory_dataset(WIDE_DATASET_PATH)

    epsilon_high_dataset = load_trajectory_dataset(OOD_EPSILON_HIGH_PATH)

    epsilon_low_dataset = load_trajectory_dataset(OOD_EPSILON_LOW_PATH)

    stress_dataset = load_trajectory_dataset(OOD_INITIAL_CONDITIONS_PATH)

    print("Extracting initial-condition features...")

    original_train = make_feature_table(
        original_dataset,
        indices=original_dataset.splits.train,
        eval_dataset="original_train",
        split_name="train",
        high_frequency_cutoff=args.high_frequency_cutoff,
    )

    wide_train = make_feature_table(
        wide_dataset,
        indices=wide_dataset.splits.train,
        eval_dataset="wide_train",
        split_name="train",
        high_frequency_cutoff=args.high_frequency_cutoff,
    )

    evaluation_features: dict[str, pd.DataFrame] = {
        "id": make_feature_table(
            original_dataset,
            indices=original_dataset.splits.test,
            eval_dataset="id",
            split_name="test",
            high_frequency_cutoff=args.high_frequency_cutoff,
        ),
        "wide_id": make_feature_table(
            wide_dataset,
            indices=wide_dataset.splits.test,
            eval_dataset="wide_id",
            split_name="test",
            high_frequency_cutoff=args.high_frequency_cutoff,
        ),
        "ood_epsilon_high": make_feature_table(
            epsilon_high_dataset,
            indices=all_trajectory_indices(epsilon_high_dataset),
            eval_dataset="ood_epsilon_high",
            split_name="all",
            high_frequency_cutoff=args.high_frequency_cutoff,
        ),
        "ood_epsilon_low": make_feature_table(
            epsilon_low_dataset,
            indices=all_trajectory_indices(epsilon_low_dataset),
            eval_dataset="ood_epsilon_low",
            split_name="all",
            high_frequency_cutoff=args.high_frequency_cutoff,
        ),
        "ood_initial_conditions": make_feature_table(
            stress_dataset,
            indices=all_trajectory_indices(stress_dataset),
            eval_dataset="ood_initial_conditions",
            split_name="all",
            high_frequency_cutoff=args.high_frequency_cutoff,
        ),
    }

    original_train.to_csv(
        features_dir / "original_train.csv",
        index=False,
    )

    wide_train.to_csv(
        features_dir / "wide_train.csv",
        index=False,
    )

    for name, table in evaluation_features.items():
        table.to_csv(
            features_dir / f"{name}.csv",
            index=False,
        )

    common_train = pd.concat(
        [
            original_train,
            wide_train,
        ],
        ignore_index=True,
    )

    common_train.to_csv(
        features_dir / "original_wide_common_train.csv",
        index=False,
    )

    print("Fitting standardized feature geometries...")

    original_geometry = fit_standardized_feature_geometry(
        original_train,
        name="original_relative",
    )

    wide_geometry = fit_standardized_feature_geometry(
        wide_train,
        name="wide_relative",
    )

    common_geometry = fit_standardized_feature_geometry(
        common_train,
        name="original_wide_common",
    )

    print("Fitting empirical support clouds...")

    support_models: dict[str, EmpiricalSupportModel] = {
        "original_relative": fit_empirical_support_model(
            original_train,
            geometry=original_geometry,
            name="original_train",
            calibration_quantile=args.calibration_quantile,
            k_neighbors=args.k_neighbors,
        ),
        "wide_relative": fit_empirical_support_model(
            wide_train,
            geometry=wide_geometry,
            name="wide_train",
            calibration_quantile=args.calibration_quantile,
            k_neighbors=args.k_neighbors,
        ),
        "original_common": fit_empirical_support_model(
            original_train,
            geometry=common_geometry,
            name="original_train",
            calibration_quantile=args.calibration_quantile,
            k_neighbors=args.k_neighbors,
        ),
        "wide_common": fit_empirical_support_model(
            wide_train,
            geometry=common_geometry,
            name="wide_train",
            calibration_quantile=args.calibration_quantile,
            k_neighbors=args.k_neighbors,
        ),
    }

    print("Scoring evaluation initial conditions...")

    scored_feature_tables = [
        score_feature_table_across_supports(
            table,
            support_models=support_models,
        )
        for table in evaluation_features.values()
    ]

    support_scores = pd.concat(
        scored_feature_tables,
        ignore_index=True,
    )

    support_scores.to_csv(
        scores_dir / "support_scores_by_trajectory.csv",
        index=False,
    )

    support_score_summary = aggregate_support_scores(support_scores)

    support_score_summary.to_csv(
        summaries_dir / "support_scores_by_eval_and_ic_kind.csv",
        index=False,
    )

    print("Saving raw feature correlation matrices...")

    save_feature_correlations(
        original_train,
        name="original_train",
        output_dir=correlations_dir,
    )

    save_feature_correlations(
        wide_train,
        name="wide_train",
        output_dir=correlations_dir,
    )

    save_feature_correlations(
        common_train,
        name="original_wide_common_train",
        output_dir=correlations_dir,
    )

    method_specs = [
        (
            "baseline_original_512",
            Path("results/evaluations/rollouts/" "seed_sensitivity/allen_cahn"),
            "original",
        ),
        (
            "short_rollout_k3",
            Path(
                "results/evaluations/rollouts/ablations/"
                "short_rollout/allen_cahn/short_rollout_k3"
            ),
            "original",
        ),
        (
            "original_k3_gradient_10",
            Path(
                "results/evaluations/rollouts/ablations/"
                "combined/allen_cahn/tier_a/"
                "original_k3_gradient_10"
            ),
            "original",
        ),
        (
            "wide_ic_512",
            Path(
                "results/evaluations/rollouts/ablations/"
                "data_support/allen_cahn/wide_ic_512"
            ),
            "wide",
        ),
        (
            "wide_ic_k3",
            Path(
                "results/evaluations/rollouts/ablations/"
                "combined/allen_cahn/tier_a/wide_ic_k3"
            ),
            "wide",
        ),
    ]

    print("Collecting per-trajectory rollout metrics...")

    rollout_metrics, method_training_support = collect_rollout_metrics(
        method_specs=method_specs,
    )

    rollout_metrics.to_csv(
        rollouts_dir / "selected_rollout_metrics_by_seed.csv",
        index=False,
    )

    print("Joining rollout metrics with support geometry...")

    joined = join_rollout_metrics_with_support_scores(
        rollout_metrics,
        support_scores,
        method_training_support=method_training_support,
        relative_prefix_by_support={
            "original": "original_relative",
            "wide": "wide_relative",
        },
        common_prefix_by_support={
            "original": "original_common",
            "wide": "wide_common",
        },
    )

    joined.to_csv(
        rollouts_dir / "rollout_geometry_by_seed.csv",
        index=False,
    )

    aggregated = aggregate_rollout_geometry_by_trajectory(joined)

    aggregated.to_csv(
        rollouts_dir / "rollout_geometry_by_trajectory.csv",
        index=False,
    )

    summary = {
        "equation": "allen_cahn",
        "high_frequency_cutoff": args.high_frequency_cutoff,
        "calibration_quantile": args.calibration_quantile,
        "k_neighbors": args.k_neighbors,
        "datasets": {
            "original": str(ORIGINAL_DATASET_PATH),
            "wide": str(WIDE_DATASET_PATH),
            "ood_epsilon_high": str(OOD_EPSILON_HIGH_PATH),
            "ood_epsilon_low": str(OOD_EPSILON_LOW_PATH),
            "ood_initial_conditions": str(OOD_INITIAL_CONDITIONS_PATH),
        },
        "feature_table_rows": {
            "original_train": int(len(original_train)),
            "wide_train": int(len(wide_train)),
            **{name: int(len(table)) for name, table in evaluation_features.items()},
        },
        "geometries": {
            "original_relative": geometry_summary(original_geometry),
            "wide_relative": geometry_summary(wide_geometry),
            "original_wide_common": geometry_summary(common_geometry),
        },
        "support_models": {
            name: support_model_summary(model) for name, model in support_models.items()
        },
        "methods": {
            method_name: {
                "root": str(method_root),
                "training_support": training_support,
            }
            for method_name, method_root, training_support in method_specs
        },
        "output_rows": {
            "support_scores": int(len(support_scores)),
            "rollout_metrics_by_seed": int(len(rollout_metrics)),
            "rollout_geometry_by_seed": int(len(joined)),
            "rollout_geometry_by_trajectory": int(len(aggregated)),
        },
    }

    summary_path = output_dir / "support_geometry_summary.json"

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 88)
    print("Allen--Cahn support-geometry Phase 2C complete")
    print("=" * 88)
    print(f"Original training ICs: {len(original_train)}")
    print(f"Wide training ICs:     {len(wide_train)}")
    print(f"Scored evaluation ICs: {len(support_scores)}")
    print(f"Joined rollout rows:   {len(joined)}")
    print(f"Output directory:      {output_dir}")
    print(f"Summary:               {summary_path}")


if __name__ == "__main__":
    main()
