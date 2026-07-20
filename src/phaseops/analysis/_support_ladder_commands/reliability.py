"""Run formal inferential analysis of the Allen--Cahn support ladder."""

from __future__ import annotations

import argparse
import json
from typing import Any

import pandas as pd

from phaseops.analysis._support_ladder_commands import emit as _emit
from phaseops.analysis.formal_ladder_inference import (
    bootstrap_shell_controlled_correlations,
    compare_reliability_models,
    paired_support_bootstrap,
)
from phaseops.paths import DEFAULT_PATHS

RESULT_ROOT = DEFAULT_PATHS.results_root / "support_geometry/allen_cahn/support_ladder"

INPUT_DIR = RESULT_ROOT / "rollouts"

OUTPUT_DIR = RESULT_ROOT / "reliability"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--n-paired-bootstrap",
        type=int,
        default=5000,
    )

    parser.add_argument(
        "--n-correlation-bootstrap",
        type=int,
        default=2000,
    )

    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20260719,
    )

    return parser.parse_args()


def records(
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

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    trajectory_path = INPUT_DIR / "support_ladder_rollouts_by_trajectory.csv"

    trajectories = pd.read_csv(
        trajectory_path,
        low_memory=False,
    )

    _emit("Cross-validating formal reliability models...")

    model_summary, coefficients = compare_reliability_models(
        trajectories,
        n_splits=args.n_splits,
        seed=args.seed,
    )

    model_summary.to_csv(
        OUTPUT_DIR / "reliability_model_comparison.csv",
        index=False,
    )

    coefficients.to_csv(
        OUTPUT_DIR / "reliability_model_coefficients.csv",
        index=False,
    )

    _emit("Bootstrapping paired support transitions...")

    paired = paired_support_bootstrap(
        trajectories,
        n_bootstrap=(args.n_paired_bootstrap),
        seed=args.seed + 1,
    )

    paired.to_csv(
        OUTPUT_DIR / "paired_support_bootstrap.csv",
        index=False,
    )

    _emit("Bootstrapping shell-controlled correlations...")

    correlations = bootstrap_shell_controlled_correlations(
        trajectories,
        n_bootstrap=(args.n_correlation_bootstrap),
        seed=args.seed + 2,
    )

    correlations.to_csv(
        OUTPUT_DIR / "shell_controlled_correlations.csv",
        index=False,
    )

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
        "best_cross_validated_models": (records(best_models)),
        "s2_to_s3_paired_results": (records(s2_to_s3)),
        "shell_controlled_correlations": (records(correlations)),
        "selection_status": (
            "Inferential reliability analysis complete; "
            "formal breakpoint analysis remains separate."
        ),
        "uncertainty_scope": (
            "Paired intervals resample shell trajectories after "
            "averaging the three trained model seeds. They quantify "
            "trajectory-sampling uncertainty conditional on the trained "
            "three-seed ensemble."
        ),
    }

    summary_path = OUTPUT_DIR / "support_ladder_reliability_summary.json"

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    _emit()
    _emit("=" * 88)
    _emit("Allen--Cahn formal-ladder inference complete")
    _emit("=" * 88)

    for target in sorted(model_summary["target"].unique()):
        _emit()
        _emit(target)

        _emit(
            model_summary.loc[model_summary["target"] == target]
            .sort_values("cv_rmse_log10")
            .head(5)
            .to_string(
                index=False,
                float_format=lambda value: (f"{value:.6f}"),
            )
        )

    _emit()
    _emit(f"Output directory: {OUTPUT_DIR}")

    _emit(f"Summary:          {summary_path}")


if __name__ == "__main__":
    main()
