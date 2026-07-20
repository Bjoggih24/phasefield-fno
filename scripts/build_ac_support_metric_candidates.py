"""Construct Allen--Cahn support-metric candidates from frozen feature tables.

This script uses the raw feature and rollout tables from support-geometry analysis.
It does not rerun neural models or modify the generic evaluation pipeline.

For each named feature set, it constructs:

- a common geometry fitted on pooled original and wide training ICs;
- global original and wide empirical support clouds;
- family-conditioned original and wide empirical support clouds;
- raw nearest-neighbor and mean-k-nearest distances;
- calibrated normalized support scores;
- rollout-error tables matched to each model's actual training support.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from phaseops.analysis.support_geometry import (
    IC_FEATURE_SETS,
    EmpiricalSupportModel,
    StandardizedFeatureGeometry,
    fit_empirical_support_model,
    fit_standardized_feature_geometry,
    score_feature_table_against_support,
)
from phaseops.analysis.support_pipeline import (
    aggregate_rollout_geometry_by_trajectory,
    fit_family_conditioned_support_models,
    score_feature_table_against_family_support,
)

EVALUATION_FEATURE_FILES: tuple[str, ...] = (
    "id",
    "wide_id",
    "ood_epsilon_high",
    "ood_epsilon_low",
    "ood_initial_conditions",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--analysis-root",
        type=Path,
        default=Path("results/analysis/support_geometry/allen_cahn"),
        help="Existing support-geometry analysis directory.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=("Output directory. Defaults to " "<analysis-root>/metric_candidates."),
    )

    parser.add_argument(
        "--calibration-quantile",
        type=float,
        default=0.95,
        help="Leave-one-out distance quantile used for normalization.",
    )

    parser.add_argument(
        "--k-neighbors",
        type=int,
        default=5,
        help="Number of neighbors for the mean-k-nearest diagnostic.",
    )

    return parser.parse_args()


def require_file(path: Path) -> None:
    """Require one existing support-geometry artifact."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Required support-geometry artifact does not exist: {path}"
        )


def load_csv(path: Path) -> pd.DataFrame:
    """Load and validate a non-empty CSV table."""
    require_file(path)
    table = pd.read_csv(path)

    if table.empty:
        raise ValueError(f"CSV table is empty: {path}")

    return table


def geometry_summary(
    geometry: StandardizedFeatureGeometry,
) -> dict[str, Any]:
    """Return a JSON-serializable geometry summary."""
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
    """Return a JSON-serializable support-model summary."""
    return {
        "name": model.name,
        "geometry": model.geometry.name,
        "n_reference": model.n_reference,
        "k_neighbors": model.k_neighbors,
        "calibration_quantile": (model.calibration_quantile),
        "nearest_radius": model.nearest_radius,
        "knn_mean_radius": model.knn_mean_radius,
        "nearest_score_available": (model.nearest_radius > 0.0),
        "knn_mean_score_available": (model.knn_mean_radius > 0.0),
        "leave_one_out_nearest": {
            "min": float(np.min(model.leave_one_out_nearest_distances)),
            "median": float(np.median(model.leave_one_out_nearest_distances)),
            "mean": float(np.mean(model.leave_one_out_nearest_distances)),
            "q95": float(
                np.quantile(
                    model.leave_one_out_nearest_distances,
                    0.95,
                )
            ),
            "max": float(np.max(model.leave_one_out_nearest_distances)),
        },
    }


def add_candidate_metadata(
    scored: pd.DataFrame,
    *,
    feature_set: str,
    reference_support: str,
    conditioning: str,
) -> pd.DataFrame:
    """Attach identifiers defining one candidate support metric."""
    result = scored.copy()

    result["feature_set"] = feature_set
    result["reference_support"] = reference_support
    result["support_conditioning"] = conditioning

    if conditioning == "global":
        result["support_reference_family"] = "all"

    return result


def validate_unique_evaluation_rows(
    table: pd.DataFrame,
) -> None:
    """Require one feature row per evaluation trajectory."""
    key_columns = [
        "eval_dataset",
        "trajectory_index",
    ]

    missing = [column for column in key_columns if column not in table.columns]

    if missing:
        raise ValueError(
            "Evaluation feature table is missing key columns: " + ", ".join(missing)
        )

    duplicated = table.duplicated(
        key_columns,
        keep=False,
    )

    if duplicated.any():
        duplicate_rows = table.loc[
            duplicated,
            key_columns,
        ]

        raise ValueError(
            "Evaluation feature table contains duplicate keys:\n"
            + duplicate_rows.to_string(index=False)
        )


def join_candidates_to_rollouts(
    rollout_metrics: pd.DataFrame,
    candidate_scores: pd.DataFrame,
    *,
    method_training_support: dict[str, str],
) -> pd.DataFrame:
    """Join every rollout row to all metrics for its training support."""
    required_rollout_columns = {
        "method",
        "equation",
        "seed",
        "eval_dataset",
        "trajectory_index",
        "ic_kind",
    }

    missing_rollout_columns = required_rollout_columns - set(rollout_metrics.columns)

    if missing_rollout_columns:
        raise ValueError(
            "Rollout metrics are missing required columns: "
            + ", ".join(sorted(missing_rollout_columns))
        )

    result = rollout_metrics.copy()

    result["training_support"] = result["method"].map(method_training_support)

    if result["training_support"].isna().any():
        missing_methods = sorted(
            result.loc[
                result["training_support"].isna(),
                "method",
            ]
            .astype(str)
            .unique()
        )

        raise ValueError(
            "Training support is missing for methods: " + ", ".join(missing_methods)
        )

    candidate_payload = candidate_scores.rename(
        columns={
            "reference_support": "training_support",
        }
    ).copy()

    candidate_key_columns = [
        "eval_dataset",
        "trajectory_index",
        "training_support",
        "feature_set",
        "support_conditioning",
    ]

    duplicated_candidates = candidate_payload.duplicated(
        candidate_key_columns,
        keep=False,
    )

    if duplicated_candidates.any():
        duplicate_rows = candidate_payload.loc[
            duplicated_candidates,
            candidate_key_columns,
        ]

        raise ValueError(
            "Candidate support table contains duplicate keys:\n"
            + duplicate_rows.to_string(index=False)
        )

    join_keys = [
        "eval_dataset",
        "trajectory_index",
        "training_support",
    ]

    overlapping_non_keys = (set(result.columns) & set(candidate_payload.columns)) - set(
        join_keys
    )

    payload_columns = join_keys + [
        column
        for column in candidate_payload.columns
        if (column not in overlapping_non_keys and column not in join_keys)
    ]

    joined = result.merge(
        candidate_payload[payload_columns],
        on=join_keys,
        how="left",
        validate="many_to_many",
        indicator=True,
    )

    unmatched = joined["_merge"] != "both"

    if unmatched.any():
        missing_keys = joined.loc[
            unmatched,
            join_keys,
        ].drop_duplicates()

        raise ValueError(
            "Some rollout rows could not be matched to "
            "candidate support metrics:\n" + missing_keys.to_string(index=False)
        )

    joined = joined.drop(columns="_merge")

    expected_candidates_per_rollout = len(IC_FEATURE_SETS) * 2

    rollout_key_columns = [
        "method",
        "seed",
        "eval_dataset",
        "trajectory_index",
    ]

    candidate_counts = joined.groupby(
        rollout_key_columns,
        dropna=False,
    ).size()

    invalid_counts = candidate_counts != expected_candidates_per_rollout

    if invalid_counts.any():
        bad_counts = candidate_counts.loc[invalid_counts]

        raise ValueError(
            "Each rollout row should match exactly "
            f"{expected_candidates_per_rollout} candidate "
            "metrics, but some counts differed:\n" + bad_counts.to_string()
        )

    return joined


def main() -> None:
    args = parse_args()

    analysis_root = args.analysis_root
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else analysis_root / "metric_candidates"
    )

    features_dir = analysis_root / "features"
    rollouts_dir = analysis_root / "rollouts"

    geometry_summary_path = analysis_root / "support_geometry_summary.json"

    require_file(geometry_summary_path)

    geometry_summary = json.loads(geometry_summary_path.read_text(encoding="utf-8"))

    original_train = load_csv(features_dir / "original_train.csv")

    wide_train = load_csv(features_dir / "wide_train.csv")

    evaluation_tables = [
        load_csv(features_dir / f"{name}.csv") for name in EVALUATION_FEATURE_FILES
    ]

    evaluation_features = pd.concat(
        evaluation_tables,
        ignore_index=True,
    )

    validate_unique_evaluation_rows(evaluation_features)

    common_train = pd.concat(
        [
            original_train,
            wide_train,
        ],
        ignore_index=True,
    )

    rollout_metrics = load_csv(rollouts_dir / "selected_rollout_metrics_by_seed.csv")

    raw_method_specs = geometry_summary.get("methods", {})

    if not isinstance(raw_method_specs, dict):
        raise ValueError(
            "Support-geometry summary does not contain a valid " "methods mapping."
        )

    method_training_support = {
        str(method): str(spec["training_support"])
        for method, spec in raw_method_specs.items()
    }

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    candidate_frames: list[pd.DataFrame] = []
    specification: dict[str, Any] = {
        "calibration_quantile": (args.calibration_quantile),
        "k_neighbors": args.k_neighbors,
        "feature_sets": {},
    }

    for feature_set_name, feature_columns in IC_FEATURE_SETS.items():
        print("Building metric candidates for " f"{feature_set_name!r}...")

        geometry = fit_standardized_feature_geometry(
            common_train,
            name=("original_wide_common__" f"{feature_set_name}"),
            feature_columns=feature_columns,
        )

        global_support_models = {
            "original": fit_empirical_support_model(
                original_train,
                geometry=geometry,
                name=("original_train_global__" f"{feature_set_name}"),
                calibration_quantile=(args.calibration_quantile),
                k_neighbors=args.k_neighbors,
            ),
            "wide": fit_empirical_support_model(
                wide_train,
                geometry=geometry,
                name=("wide_train_global__" f"{feature_set_name}"),
                calibration_quantile=(args.calibration_quantile),
                k_neighbors=args.k_neighbors,
            ),
        }

        family_support_models = {
            "original": (
                fit_family_conditioned_support_models(
                    original_train,
                    geometry=geometry,
                    name_prefix=("original_train_family__" f"{feature_set_name}"),
                    calibration_quantile=(args.calibration_quantile),
                    k_neighbors=args.k_neighbors,
                )
            ),
            "wide": (
                fit_family_conditioned_support_models(
                    wide_train,
                    geometry=geometry,
                    name_prefix=("wide_train_family__" f"{feature_set_name}"),
                    calibration_quantile=(args.calibration_quantile),
                    k_neighbors=args.k_neighbors,
                )
            ),
        }

        for support_name in (
            "original",
            "wide",
        ):
            globally_scored = score_feature_table_against_support(
                evaluation_features,
                support_model=(global_support_models[support_name]),
            )

            candidate_frames.append(
                add_candidate_metadata(
                    globally_scored,
                    feature_set=feature_set_name,
                    reference_support=support_name,
                    conditioning="global",
                )
            )

            family_scored = score_feature_table_against_family_support(
                evaluation_features,
                family_support_models=(family_support_models[support_name]),
            )

            candidate_frames.append(
                add_candidate_metadata(
                    family_scored,
                    feature_set=feature_set_name,
                    reference_support=support_name,
                    conditioning="family",
                )
            )

        specification["feature_sets"][feature_set_name] = {
            "feature_columns": list(feature_columns),
            "geometry": geometry_summary(geometry),
            "global_support_models": {
                name: support_model_summary(model)
                for name, model in global_support_models.items()
            },
            "family_support_models": {
                support_name: {
                    family: support_model_summary(model)
                    for family, model in models.items()
                }
                for support_name, models in family_support_models.items()
            },
        }

    candidate_scores = pd.concat(
        candidate_frames,
        ignore_index=True,
    )

    candidate_scores = candidate_scores.sort_values(
        [
            "feature_set",
            "support_conditioning",
            "reference_support",
            "eval_dataset",
            "trajectory_index",
        ]
    ).reset_index(drop=True)

    candidate_scores_path = output_dir / "support_metric_candidates_by_trajectory.csv"

    candidate_scores.to_csv(
        candidate_scores_path,
        index=False,
    )

    joined = join_candidates_to_rollouts(
        rollout_metrics,
        candidate_scores,
        method_training_support=(method_training_support),
    )

    joined = joined.sort_values(
        [
            "method",
            "seed",
            "eval_dataset",
            "trajectory_index",
            "feature_set",
            "support_conditioning",
        ]
    ).reset_index(drop=True)

    joined_path = output_dir / "rollout_metric_candidates_by_seed.csv"

    joined.to_csv(
        joined_path,
        index=False,
    )

    aggregated = aggregate_rollout_geometry_by_trajectory(
        joined,
        additional_group_columns=(
            "feature_set",
            "support_conditioning",
        ),
    )

    aggregated_path = output_dir / "rollout_metric_candidates_by_trajectory.csv"

    aggregated.to_csv(
        aggregated_path,
        index=False,
    )

    specification["output_rows"] = {
        "support_metric_candidates": int(len(candidate_scores)),
        "rollout_metric_candidates_by_seed": int(len(joined)),
        "rollout_metric_candidates_by_trajectory": int(len(aggregated)),
    }

    specification_path = output_dir / "metric_candidate_specifications.json"

    specification_path.write_text(
        json.dumps(
            specification,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 88)
    print("Allen--Cahn support-metric candidate construction complete")
    print("=" * 88)
    print("Feature sets:               " f"{len(IC_FEATURE_SETS)}")
    print("Candidate support rows:     " f"{len(candidate_scores)}")
    print("Joined rollout rows:        " f"{len(joined)}")
    print("Aggregated trajectory rows: " f"{len(aggregated)}")
    print("Output directory:           " f"{output_dir}")
    print("Specification:              " f"{specification_path}")


if __name__ == "__main__":
    main()
