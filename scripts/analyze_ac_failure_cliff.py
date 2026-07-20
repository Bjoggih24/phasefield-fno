"""Estimate Allen--Cahn failure boundaries using the frozen support metric."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from phaseops.analysis.failure_cliff import (
    summarize_failure_boundaries,
)
from phaseops.analysis.metric_comparison import (
    build_metric_long_table,
)

PRIMARY_CANDIDATE_KEY = "reduced__family__raw_knn_mean"

CONTROL_CANDIDATE_KEYS: tuple[str, ...] = (
    "spectral__family__raw_knn_mean",
    "direct_hf_ratio__direct_feature",
    "direct_spectral_k95__direct_feature",
)


GROUP_COLUMNS: tuple[str, ...] = (
    "method",
    "analysis_subset",
    "candidate_key",
    "candidate_name",
    "feature_set",
    "support_conditioning",
    "diagnostic_name",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--analysis-root",
        type=Path,
        default=Path("results/analysis/support_geometry/" "allen_cahn"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--confidence-level",
        type=float,
        default=0.95,
    )

    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--min-segment-size",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20260715,
    )

    return parser.parse_args()


def load_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV file does not exist: {path}")

    table = pd.read_csv(
        path,
        low_memory=False,
    )

    if table.empty:
        raise ValueError(f"Required CSV file is empty: {path}")

    return table


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON file does not exist: {path}")

    return json.loads(path.read_text(encoding="utf-8"))


def validate_frozen_spec(
    specification: dict[str, Any],
) -> None:
    if specification.get("status") != "frozen":
        raise ValueError("Support metric specification is not frozen.")

    primary = specification.get(
        "primary_metric",
        {},
    )

    if primary.get("candidate_key") != PRIMARY_CANDIDATE_KEY:
        raise ValueError(
            "Frozen primary candidate does not match "
            "the support-distance failure-boundary analysis."
        )

    if primary.get("normalization") != "none":
        raise ValueError("Frozen primary metric must use raw distance.")

    geometry = primary.get(
        "geometry",
        {},
    )

    if geometry.get("refit_for_confirmatory_support_ladder"):
        raise ValueError("Frozen geometry incorrectly permits refitting.")


def add_analysis_subsets(
    table: pd.DataFrame,
) -> pd.DataFrame:
    all_ood = table.copy()
    all_ood["analysis_subset"] = "all_ood"

    random_fourier = table.loc[table["ic_kind"] == "random_fourier"].copy()

    random_fourier["analysis_subset"] = "random_fourier"

    return pd.concat(
        [
            all_ood,
            random_fourier,
        ],
        ignore_index=True,
    )


def json_records(
    table: pd.DataFrame,
) -> list[dict[str, Any]]:
    return json.loads(
        table.to_json(
            orient="records",
            double_precision=15,
        )
    )


def main() -> None:
    args = parse_args()

    root = args.analysis_root
    candidate_dir = root / "metric_candidates"

    output_dir = (
        args.output_dir if args.output_dir is not None else root / "failure_cliff"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    frozen_spec = load_json(root / "frozen_metric_spec.json")

    validate_frozen_spec(frozen_spec)

    trajectory_candidates = load_csv(
        candidate_dir / "rollout_metric_candidates_by_trajectory.csv"
    )

    seed_candidates = load_csv(candidate_dir / "rollout_metric_candidates_by_seed.csv")

    print("Building trajectory-level diagnostic table...")

    trajectory_long = build_metric_long_table(
        trajectory_candidates,
        error_column=("model_relative_l2_final_mean"),
    )

    selected_keys = {
        PRIMARY_CANDIDATE_KEY,
        *CONTROL_CANDIDATE_KEYS,
    }

    selected = trajectory_long.loc[
        (trajectory_long["eval_dataset"] == "ood_initial_conditions")
        & trajectory_long["candidate_key"].isin(selected_keys)
    ].copy()

    selected = add_analysis_subsets(selected)

    selected.to_csv(
        output_dir / "selected_boundary_data.csv",
        index=False,
    )

    print("Comparing boundary models for " "the primary metric and controls...")

    comparison = summarize_failure_boundaries(
        selected,
        group_columns=GROUP_COLUMNS,
        distance_column="diagnostic_value",
        error_column="rollout_error",
        n_bootstrap=0,
        n_splits=args.n_splits,
        seed=args.seed,
        min_segment_size=(args.min_segment_size),
    )

    comparison.to_csv(
        output_dir / "boundary_model_comparison.csv",
        index=False,
    )

    primary = selected.loc[selected["candidate_key"] == PRIMARY_CANDIDATE_KEY].copy()

    print("Bootstrapping the frozen primary metric...")

    primary_bootstrap = summarize_failure_boundaries(
        primary,
        group_columns=GROUP_COLUMNS,
        distance_column="diagnostic_value",
        error_column="rollout_error",
        n_bootstrap=args.n_bootstrap,
        confidence_level=(args.confidence_level),
        n_splits=args.n_splits,
        seed=args.seed,
        min_segment_size=(args.min_segment_size),
    )

    primary_bootstrap.to_csv(
        output_dir / "primary_boundary_bootstrap.csv",
        index=False,
    )

    print("Computing model-seed boundary stability...")

    seed_long = build_metric_long_table(
        seed_candidates,
        error_column=("model_relative_l2_final"),
    )

    seed_primary = seed_long.loc[
        (seed_long["eval_dataset"] == "ood_initial_conditions")
        & (seed_long["candidate_key"] == PRIMARY_CANDIDATE_KEY)
    ].copy()

    seed_primary = add_analysis_subsets(seed_primary)

    seed_summary = summarize_failure_boundaries(
        seed_primary,
        group_columns=(
            "method",
            "seed",
            "analysis_subset",
            "candidate_key",
        ),
        distance_column="diagnostic_value",
        error_column="rollout_error",
        n_bootstrap=0,
        n_splits=args.n_splits,
        seed=args.seed + 2,
        min_segment_size=(args.min_segment_size),
    )

    seed_summary.to_csv(
        output_dir / "primary_boundary_by_seed.csv",
        index=False,
    )

    summary = {
        "analysis": "support_distance_failure_boundary",
        "status": "complete",
        "frozen_metric": (PRIMARY_CANDIDATE_KEY),
        "control_metrics": list(CONTROL_CANDIDATE_KEYS),
        "error_response": ("model_relative_l2_final_mean"),
        "distance_transform": "log1p",
        "error_transform": "log10",
        "models_compared": [
            "linear",
            "continuous_segmented",
            "discontinuous_threshold",
        ],
        "n_bootstrap": args.n_bootstrap,
        "confidence_level": (args.confidence_level),
        "n_splits": args.n_splits,
        "min_segment_size": (args.min_segment_size),
        "seed": args.seed,
        "output_rows": {
            "selected_boundary_data": int(len(selected)),
            "boundary_model_comparison": int(len(comparison)),
            "primary_boundary_bootstrap": int(len(primary_bootstrap)),
            "primary_boundary_by_seed": int(len(seed_summary)),
        },
        "primary_results": json_records(primary_bootstrap),
        "interpretation_rule": {
            "positive_delta_bic": (
                "the nonlinear model is preferred " "over the linear model"
            ),
            "continuous_boundary": (
                "a positive slope change indicates " "steepening after the breakpoint"
            ),
            "threshold_boundary": (
                "a positive jump indicates abrupt " "error growth at the threshold"
            ),
            "minimum_evidence": (
                "prefer a cliff interpretation only "
                "when BIC, cross-validation, and the "
                "direction of change agree"
            ),
        },
    }

    summary_path = output_dir / "failure_cliff_summary.json"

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
    print("Allen--Cahn support-distance failure-boundary analysis complete")
    print("=" * 88)
    print("Selected boundary rows:      " f"{len(selected)}")
    print("Boundary comparison groups:  " f"{len(comparison)}")
    print("Primary bootstrap groups:    " f"{len(primary_bootstrap)}")
    print("Seed boundary groups:        " f"{len(seed_summary)}")
    print("Output directory:            " f"{output_dir}")
    print("Summary:                     " f"{summary_path}")


if __name__ == "__main__":
    main()
