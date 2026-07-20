"""Bootstrap shell-adjusted Allen--Cahn ladder breakpoints."""

from __future__ import annotations

import argparse
import json
from typing import Any

import pandas as pd

from phaseops.analysis._support_ladder_commands import emit as _emit
from phaseops.analysis.formal_ladder_adjusted_breakpoint_bootstrap import (
    bootstrap_selected_adjusted_breakpoints,
)
from phaseops.paths import DEFAULT_PATHS

RESULT_ROOT = DEFAULT_PATHS.results_root / "support_geometry/allen_cahn/support_ladder"

ROOT = RESULT_ROOT / "breakpoints/bootstrap"

TRAJECTORY_PATH = RESULT_ROOT / "rollouts/support_ladder_rollouts_by_trajectory.csv"

COMPARISON_PATH = (
    RESULT_ROOT
    / "breakpoints/shell_adjusted/shell_adjusted_breakpoint_model_comparison.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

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
        "--min-segment-size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--max-breakpoint-candidates",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20260722,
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

    ROOT.mkdir(parents=True, exist_ok=True)

    trajectories = pd.read_csv(
        TRAJECTORY_PATH,
        low_memory=False,
    )

    comparison = pd.read_csv(
        COMPARISON_PATH,
        low_memory=False,
    )

    _emit("Bootstrapping selected shell-adjusted breakpoints...")

    samples, summary = bootstrap_selected_adjusted_breakpoints(
        trajectories,
        comparison,
        n_bootstrap=(args.n_bootstrap),
        confidence_level=(args.confidence_level),
        seed=args.seed,
        min_segment_size=(args.min_segment_size),
        max_breakpoint_candidates=(args.max_breakpoint_candidates),
    )

    samples_path = ROOT / "shell_adjusted_breakpoint_bootstrap_samples.csv"

    summary_path = ROOT / "shell_adjusted_breakpoint_bootstrap_summary.csv"

    samples.to_csv(
        samples_path,
        index=False,
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    metadata = {
        "analysis": "shell_adjusted_breakpoint_bootstrap",
        "status": "complete",
        "n_selected_combinations": int(len(summary)),
        "n_bootstrap_requested_per_combination": int(args.n_bootstrap),
        "confidence_level": float(args.confidence_level),
        "min_segment_size": int(args.min_segment_size),
        "max_breakpoint_candidates": int(args.max_breakpoint_candidates),
        "seed": int(args.seed),
        "selection_scope": (
            "All support-target combinations selected as continuous segmented "
            "by the shell-adjusted breakpoint comparison."
        ),
        "uncertainty_scope": (
            "Trajectories are resampled with replacement "
            "within each shell after averaging the three "
            "trained model seeds. Intervals are conditional "
            "on the trained three-seed ensemble."
        ),
        "interpretation_status": (
            "Bootstrap diagnostics generated; robust " "breakpoints not yet declared."
        ),
        "results": records(summary),
    }

    metadata_path = ROOT / "shell_adjusted_breakpoint_bootstrap_summary.json"

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    display_columns = [
        "support_level",
        "target",
        "bootstrap_valid_fraction",
        "point_breakpoint_distance",
        "breakpoint_distance_median",
        "breakpoint_distance_ci_low",
        "breakpoint_distance_ci_high",
        "bic_support_fraction",
        "flattening_fraction",
        "segment_boundary_contact_fraction",
        "interior_fifteen_percent_fraction",
    ]

    _emit()
    _emit("=" * 105)
    _emit("Shell-adjusted breakpoint bootstrap complete")
    _emit("=" * 105)

    _emit(
        summary[display_columns].to_string(
            index=False,
            float_format=lambda value: (f"{value:.6f}"),
        )
    )

    _emit()
    _emit(f"Samples: {samples_path}")
    _emit(f"Summary: {summary_path}")
    _emit(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
