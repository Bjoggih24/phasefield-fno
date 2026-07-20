"""Freeze final conclusions from the Allen--Cahn support ladder."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from phaseops.analysis._support_ladder_commands import emit as _emit
from phaseops.analysis.formal_ladder_synthesis import (
    QUALIFIED_THRESHOLDS,
    STRONG_THRESHOLDS,
    synthesize_breakpoint_evidence,
)
from phaseops.paths import DEFAULT_PATHS

RESULT_ROOT = DEFAULT_PATHS.results_root / "support_geometry/allen_cahn/support_ladder"

ROLLOUT_ROOT = RESULT_ROOT / "rollouts"

ADJUSTED_ROOT = RESULT_ROOT / "breakpoints/shell_adjusted"

BOOTSTRAP_ROOT = RESULT_ROOT / "breakpoints/bootstrap"

OUTPUT_DIR = RESULT_ROOT / "synthesis"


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
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison = pd.read_csv(
        ADJUSTED_ROOT / "shell_adjusted_breakpoint_model_comparison.csv",
        low_memory=False,
    )

    bootstrap = pd.read_csv(
        BOOTSTRAP_ROOT / "shell_adjusted_breakpoint_bootstrap_summary.csv",
        low_memory=False,
    )

    final_error_matrix = pd.read_csv(
        ROLLOUT_ROOT / "final_error_mean_matrix.csv",
        index_col=0,
    )

    maximum_error_matrix = pd.read_csv(
        ROLLOUT_ROOT / "max_over_time_error_matrix.csv",
        index_col=0,
    )

    correlations = pd.read_csv(
        ROLLOUT_ROOT / "distance_error_correlations_by_support.csv",
        low_memory=False,
    )

    evidence = synthesize_breakpoint_evidence(
        comparison,
        bootstrap,
    )

    evidence_path = OUTPUT_DIR / "breakpoint_evidence_synthesis.csv"

    evidence.to_csv(
        evidence_path,
        index=False,
    )

    best_support_by_shell = []

    for shell in final_error_matrix.columns:
        support = str(final_error_matrix[shell].idxmin())

        best_support_by_shell.append(
            {
                "shell": shell,
                "best_support": support,
                "mean_final_error": float(
                    final_error_matrix.loc[
                        support,
                        shell,
                    ]
                ),
            }
        )

    outer_shell_reductions = {}

    for shell in (
        "a3",
        "a4",
    ):
        original = float(
            final_error_matrix.loc[
                "s0",
                shell,
            ]
        )

        expanded = float(
            final_error_matrix.loc[
                "s2",
                shell,
            ]
        )

        outer_shell_reductions[shell] = {
            "s0_mean_final_error": original,
            "s2_mean_final_error": expanded,
            "relative_reduction": float(1.0 - expanded / original),
        }

    evidence_counts = (
        evidence["breakpoint_evidence_class"].value_counts().sort_index().to_dict()
    )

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
        "analysis_status": ("Formal Allen--Cahn support-geometry " "analysis frozen."),
        "classification_status": (
            "Descriptive post-diagnostic evidence "
            "tiers, not additional hypothesis tests."
        ),
        "strong_thresholds": (STRONG_THRESHOLDS),
        "qualified_thresholds": (QUALIFIED_THRESHOLDS),
        "evidence_class_counts": (evidence_counts),
        "best_support_by_shell": (best_support_by_shell),
        "outer_shell_s0_to_s2_reductions": (outer_shell_reductions),
        "final_error_matrix": (final_error_matrix.to_dict(orient="index")),
        "maximum_error_matrix": (maximum_error_matrix.to_dict(orient="index")),
        "distance_error_correlations": (records(correlations)),
        "breakpoint_evidence": (records(evidence[selected_columns])),
        "principal_conclusion": (
            "Narrow training support produces a robust "
            "shell-adjusted reliability knee. Broader "
            "support removes catastrophic terminal-error "
            "behavior and leaves weaker, target-dependent "
            "transient knees. Under the broadest support, "
            "degradation is predominantly gradual."
        ),
        "uncertainty_scope": (
            "Trajectory bootstrap intervals are "
            "conditional on the three trained model "
            "seeds after seed averaging."
        ),
    }

    summary_path = OUTPUT_DIR / "support_ladder_synthesis_summary.json"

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
        "breakpoint_evidence_class",
        "breakpoint_reportable",
        "breakpoint_distance_median",
        "breakpoint_distance_ci_low",
        "breakpoint_distance_ci_high",
        "bic_support_fraction",
        "flattening_fraction",
    ]

    _emit()
    _emit("=" * 100)
    _emit("Formal support-geometry synthesis complete")
    _emit("=" * 100)

    _emit(
        evidence[display_columns].to_string(
            index=False,
            float_format=lambda value: (f"{value:.6f}"),
        )
    )

    _emit()
    _emit(f"Evidence: {evidence_path}")
    _emit(f"Summary:  {summary_path}")


if __name__ == "__main__":
    main()
