"""Run shell-adjusted breakpoint analysis for the Allen--Cahn ladder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from phaseops.analysis._support_ladder_commands import emit as _emit
from phaseops.analysis.formal_ladder_adjusted_breakpoints import (
    summarize_shell_adjusted_breakpoints,
)

INPUT_PATH = Path(
    "results/analysis/support_geometry/"
    "allen_cahn/formal_ladder/"
    "rollout_analysis/"
    "formal_ladder_rollouts_by_trajectory.csv"
)

OUTPUT_DIR = Path(
    "results/analysis/support_geometry/"
    "allen_cahn/formal_ladder/"
    "rollout_analysis/inference/breakpoints"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--min-segment-size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20260721,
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

    trajectories = pd.read_csv(
        INPUT_PATH,
        low_memory=False,
    )

    _emit("Comparing shell-adjusted reliability curves...")

    comparison = summarize_shell_adjusted_breakpoints(
        trajectories,
        n_splits=args.n_splits,
        min_segment_size=(args.min_segment_size),
        seed=args.seed,
    )

    comparison_path = OUTPUT_DIR / "shell_adjusted_breakpoint_model_comparison.csv"

    comparison.to_csv(
        comparison_path,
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

    decisions = comparison[decision_columns].copy()

    summary = {
        "analysis": "shell_adjusted_breakpoint_comparison",
        "status": "complete",
        "analysis_scope": (
            "Seed-averaged trajectory errors with " "shell-specific intercepts."
        ),
        "primary_comparison": (
            "Shell-adjusted linear versus continuous " "segmented reliability curves."
        ),
        "threshold_model_status": ("Exploratory secondary comparison only."),
        "folding_strategy": (
            "Five-fold cross-validation stratified " "independently within each shell."
        ),
        "n_rows": int(len(comparison)),
        "n_splits": int(args.n_splits),
        "min_segment_size": int(args.min_segment_size),
        "seed": int(args.seed),
        "selection_rule": (
            "Select continuous segmentation when it "
            "improves cross-validated RMSE and lowers "
            "BIC by at least two points relative to the "
            "shell-adjusted linear curve."
        ),
        "decisions": records(decisions),
        "bootstrap_status": (
            "Not yet run. Bootstrap only combinations "
            "that remain segmented after shell adjustment."
        ),
    }

    summary_path = OUTPUT_DIR / "shell_adjusted_breakpoint_model_summary.json"

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    display_columns = [
        "support_level",
        "target",
        "cv_rmse_log10_linear",
        "cv_rmse_log10_continuous",
        "cv_rmse_log10_threshold",
        "delta_bic_continuous_vs_linear",
        "continuous_breakpoint_distance",
        "continuous_slope_before",
        "continuous_slope_after",
        "preferred_model_cv",
        "preferred_model_bic",
        "primary_curve_shape",
    ]

    _emit()
    _emit("=" * 100)
    _emit("Shell-adjusted breakpoint comparison complete")
    _emit("=" * 100)

    _emit(
        comparison[display_columns].to_string(
            index=False,
            float_format=lambda value: (f"{value:.6f}"),
        )
    )

    _emit()
    _emit(f"Comparison: {comparison_path}")

    _emit(f"Summary:    {summary_path}")


if __name__ == "__main__":
    main()
