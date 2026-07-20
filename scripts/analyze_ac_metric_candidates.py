"""Compare Allen--Cahn support-metric candidates.

This script consumes the candidate metric tables and performs:

- point Spearman correlations on every evaluation set;
- trajectory-bootstrap confidence intervals on the OOD-IC set;
- within-family and random-Fourier-specific analyses;
- deterministic cross-validated log-error prediction;
- quantile-binned reliability summaries;
- model-seed stability analysis;
- overall, support-only, within-family, and random-Fourier rankings.

No neural model is retrained and no metric is frozen automatically.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from phaseops.analysis.metric_comparison import (
    PRIMARY_DIAGNOSTIC_NAMES,
    aggregate_candidate_rankings,
    aggregate_correlation_rankings,
    build_metric_long_table,
    reliability_bin_table,
    summarize_correlations,
    summarize_predictive_cv,
    summarize_seed_stability,
)

CANDIDATE_COLUMNS: tuple[str, ...] = (
    "feature_set",
    "support_conditioning",
    "diagnostic_name",
    "metric_source",
    "candidate_name",
    "candidate_key",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--analysis-root",
        type=Path,
        default=Path("results/analysis/support_geometry/" "allen_cahn"),
        help=("Root directory containing the " "support-metric candidates."),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=("Output directory. Defaults to " "<analysis-root>/metric_comparison."),
    )

    parser.add_argument(
        "--primary-eval-dataset",
        type=str,
        default="ood_initial_conditions",
        help=("Evaluation set used for candidate " "ranking and bootstrap analysis."),
    )

    parser.add_argument(
        "--bootstrap-family",
        type=str,
        default="random_fourier",
        help=("IC family receiving a dedicated " "bootstrap analysis."),
    )

    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
        help=("Number of trajectory-bootstrap " "replicates."),
    )

    parser.add_argument(
        "--confidence-level",
        type=float,
        default=0.95,
        help="Bootstrap confidence level.",
    )

    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help=("Number of deterministic " "cross-validation folds."),
    )

    parser.add_argument(
        "--n-reliability-bins",
        type=int,
        default=5,
        help=("Requested number of quantile " "reliability bins."),
    )

    parser.add_argument(
        "--min-samples",
        type=int,
        default=8,
        help=("Minimum finite sample count for " "correlation analysis."),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20260715,
        help=("Base seed for bootstrap and " "cross-validation reproducibility."),
    )

    return parser.parse_args()


def load_csv(path: Path) -> pd.DataFrame:
    """Load a required non-empty CSV artifact."""
    if not path.is_file():
        raise FileNotFoundError("Required analysis artifact " f"does not exist: {path}")

    table = pd.read_csv(
        path,
        low_memory=False,
    )

    if table.empty:
        raise ValueError(f"Analysis artifact is empty: {path}")

    return table


def save_csv(
    table: pd.DataFrame,
    path: Path,
) -> None:
    """Save a DataFrame with stable directory creation."""
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    table.to_csv(
        path,
        index=False,
    )


def json_records(
    table: pd.DataFrame,
    *,
    n_rows: int = 10,
) -> list[dict[str, Any]]:
    """Convert leading DataFrame rows to JSON-safe records."""
    return json.loads(
        table.head(n_rows).to_json(
            orient="records",
            double_precision=15,
        )
    )


def main() -> None:
    args = parse_args()

    metric_candidates_dir = args.analysis_root / "metric_candidates"

    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else (args.analysis_root / "metric_comparison")
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    trajectory_path = (
        metric_candidates_dir / "rollout_metric_candidates_by_trajectory.csv"
    )

    seed_path = metric_candidates_dir / "rollout_metric_candidates_by_seed.csv"

    print("Loading support-metric candidate tables...")

    trajectory_candidates = load_csv(trajectory_path)

    seed_candidates = load_csv(seed_path)

    print("Building long-form diagnostic tables...")

    trajectory_long = build_metric_long_table(
        trajectory_candidates,
        error_column=("model_relative_l2_final_mean"),
    )

    seed_long = build_metric_long_table(
        seed_candidates,
        error_column="model_relative_l2_final",
    )

    available_evaluations = set(trajectory_long["eval_dataset"].astype(str).unique())

    if args.primary_eval_dataset not in available_evaluations:
        raise ValueError(
            "Primary evaluation set "
            f"{args.primary_eval_dataset!r} "
            "is absent. Available sets: "
            f"{sorted(available_evaluations)}"
        )

    available_families = set(trajectory_long["ic_kind"].astype(str).unique())

    if args.bootstrap_family not in available_families:
        raise ValueError(
            "Bootstrap family "
            f"{args.bootstrap_family!r} "
            "is absent. Available families: "
            f"{sorted(available_families)}"
        )

    all_group_columns = (
        "method",
        "eval_dataset",
        *CANDIDATE_COLUMNS,
    )

    print("Computing point correlations across " "all evaluation sets...")

    correlations_all = summarize_correlations(
        trajectory_long,
        group_columns=all_group_columns,
        min_samples=args.min_samples,
    )

    save_csv(
        correlations_all,
        output_dir / "correlations_all_evaluations.csv",
    )

    primary = trajectory_long.loc[
        (trajectory_long["eval_dataset"] == args.primary_eval_dataset)
        & trajectory_long["diagnostic_name"].isin(PRIMARY_DIAGNOSTIC_NAMES)
    ].copy()

    primary_group_columns = (
        "method",
        *CANDIDATE_COLUMNS,
    )

    print("Bootstrapping primary OOD-IC " "correlations...")

    correlations_primary = summarize_correlations(
        primary,
        group_columns=(primary_group_columns),
        min_samples=args.min_samples,
        n_bootstrap=args.n_bootstrap,
        confidence_level=(args.confidence_level),
        bootstrap_seed=args.seed,
    )

    save_csv(
        correlations_primary,
        output_dir / "correlations_primary_bootstrap.csv",
    )

    print("Computing within-family correlations...")

    correlations_by_family = summarize_correlations(
        primary,
        group_columns=(
            "method",
            "ic_kind",
            *CANDIDATE_COLUMNS,
        ),
        min_samples=args.min_samples,
    )

    save_csv(
        correlations_by_family,
        output_dir / "correlations_primary_by_family.csv",
    )

    family_primary = primary.loc[primary["ic_kind"] == args.bootstrap_family].copy()

    print(
        "Bootstrapping dedicated family "
        "correlations for "
        f"{args.bootstrap_family!r}..."
    )

    correlations_bootstrap_family = summarize_correlations(
        family_primary,
        group_columns=(primary_group_columns),
        min_samples=args.min_samples,
        n_bootstrap=args.n_bootstrap,
        confidence_level=(args.confidence_level),
        bootstrap_seed=args.seed + 1,
    )

    save_csv(
        correlations_bootstrap_family,
        output_dir / (f"correlations_" f"{args.bootstrap_family}" "_bootstrap.csv"),
    )

    print("Running deterministic predictive " "cross-validation...")

    predictive_cv = summarize_predictive_cv(
        primary,
        group_columns=(primary_group_columns),
        shared_fold_columns=("method",),
        n_splits=args.n_splits,
        seed=args.seed,
        min_samples=max(
            args.min_samples,
            15,
        ),
    )

    save_csv(
        predictive_cv,
        output_dir / "predictive_cv_primary.csv",
    )

    print("Building reliability-bin summaries...")

    reliability = reliability_bin_table(
        primary,
        group_columns=(primary_group_columns),
        n_bins=args.n_reliability_bins,
        min_samples=max(
            args.min_samples,
            10,
        ),
    )

    save_csv(
        reliability,
        output_dir / "reliability_bins_primary.csv",
    )

    print("Computing per-model-seed correlation " "stability...")

    seed_primary = seed_long.loc[
        (seed_long["eval_dataset"] == args.primary_eval_dataset)
        & seed_long["diagnostic_name"].isin(PRIMARY_DIAGNOSTIC_NAMES)
    ].copy()

    seed_correlations = summarize_correlations(
        seed_primary,
        group_columns=(
            "method",
            "seed",
            *CANDIDATE_COLUMNS,
        ),
        min_samples=args.min_samples,
    )

    save_csv(
        seed_correlations,
        output_dir / "seed_correlations_primary.csv",
    )

    seed_stability = summarize_seed_stability(
        seed_correlations,
        candidate_columns=(CANDIDATE_COLUMNS),
    )

    save_csv(
        seed_stability,
        output_dir / "seed_stability_primary.csv",
    )

    print("Aggregating candidate rankings...")

    ranking_overall = aggregate_candidate_rankings(
        correlations_primary,
        predictive_cv,
        candidate_columns=(CANDIDATE_COLUMNS),
    )

    save_csv(
        ranking_overall,
        output_dir / "rankings_primary_overall.csv",
    )

    ranking_support_only = (
        ranking_overall.loc[ranking_overall["metric_source"] == "support"]
        .copy()
        .reset_index(drop=True)
    )

    ranking_support_only["rank"] = range(
        1,
        len(ranking_support_only) + 1,
    )

    save_csv(
        ranking_support_only,
        output_dir / "rankings_primary_support_only.csv",
    )

    ranking_within_family = aggregate_correlation_rankings(
        correlations_by_family,
        candidate_columns=(CANDIDATE_COLUMNS),
    )

    save_csv(
        ranking_within_family,
        output_dir / "rankings_primary_within_family.csv",
    )

    ranking_bootstrap_family = aggregate_correlation_rankings(
        correlations_bootstrap_family,
        candidate_columns=(CANDIDATE_COLUMNS),
    )

    save_csv(
        ranking_bootstrap_family,
        output_dir / (f"rankings_" f"{args.bootstrap_family}.csv"),
    )

    summary = {
        "analysis": "support_metric_selection",
        "status": "complete",
        "primary_eval_dataset": (args.primary_eval_dataset),
        "bootstrap_family": (args.bootstrap_family),
        "error_response": ("model_relative_l2_final_mean"),
        "primary_diagnostics": list(PRIMARY_DIAGNOSTIC_NAMES),
        "n_bootstrap": args.n_bootstrap,
        "confidence_level": (args.confidence_level),
        "n_splits": args.n_splits,
        "n_reliability_bins": (args.n_reliability_bins),
        "min_samples": args.min_samples,
        "seed": args.seed,
        "input_rows": {
            "trajectory_candidates": int(len(trajectory_candidates)),
            "seed_candidates": int(len(seed_candidates)),
            "trajectory_metric_long": int(len(trajectory_long)),
            "seed_metric_long": int(len(seed_long)),
            "primary_metric_rows": int(len(primary)),
        },
        "output_rows": {
            "correlations_all_evaluations": int(len(correlations_all)),
            "correlations_primary_bootstrap": int(len(correlations_primary)),
            "correlations_primary_by_family": int(len(correlations_by_family)),
            "correlations_bootstrap_family": int(len(correlations_bootstrap_family)),
            "predictive_cv_primary": int(len(predictive_cv)),
            "reliability_bins_primary": int(len(reliability)),
            "seed_correlations_primary": int(len(seed_correlations)),
            "seed_stability_primary": int(len(seed_stability)),
            "rankings_primary_overall": int(len(ranking_overall)),
            "rankings_primary_support_only": int(len(ranking_support_only)),
            "rankings_primary_within_family": int(len(ranking_within_family)),
            "rankings_bootstrap_family": int(len(ranking_bootstrap_family)),
        },
        "top_overall_candidates": (json_records(ranking_overall)),
        "top_support_candidates": (json_records(ranking_support_only)),
        "top_within_family_candidates": (json_records(ranking_within_family)),
        "top_bootstrap_family_candidates": (json_records(ranking_bootstrap_family)),
        "selection_status": (
            "Candidate evidence generated; " "no metric frozen automatically."
        ),
    }

    summary_path = output_dir / "metric_comparison_summary.json"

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
    print("Allen--Cahn support-metric comparison complete")
    print("=" * 88)

    print("Trajectory candidates:       " f"{len(trajectory_candidates)}")

    print("Primary diagnostic rows:     " f"{len(primary)}")

    print("Primary bootstrap groups:    " f"{len(correlations_primary)}")

    print("Within-family groups:        " f"{len(correlations_by_family)}")

    print("Seed-correlation groups:     " f"{len(seed_correlations)}")

    print("Overall ranked candidates:   " f"{len(ranking_overall)}")

    print("Output directory:            " f"{output_dir}")

    print("Summary:                     " f"{summary_path}")


if __name__ == "__main__":
    main()
