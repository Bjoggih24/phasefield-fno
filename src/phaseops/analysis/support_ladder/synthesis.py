"""Final evidence synthesis for support-ladder breakpoints."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from phaseops.analysis._validation import require_columns, require_unique_keys
from phaseops.analysis.support_ladder.schema import (
    SUPPORT_LEVELS as SUPPORT_ORDER,
)
from phaseops.analysis.support_ladder.schema import (
    TARGET_COLUMNS,
)

TARGET_ORDER: tuple[str, ...] = tuple(TARGET_COLUMNS)

STRONG_THRESHOLDS: dict[str, float] = {
    "bic_support_fraction": 0.90,
    "flattening_fraction": 0.95,
    "maximum_boundary_contact": 0.05,
    "interior_fraction": 0.80,
}

QUALIFIED_THRESHOLDS: dict[str, float] = {
    "bic_support_fraction": 0.75,
    "flattening_fraction": 0.90,
    "maximum_boundary_contact": 0.10,
    "interior_fraction": 0.75,
}


def _support_target_duplicate_message(table_name: str):
    def message(_duplicate_rows: pd.DataFrame) -> str:
        return f"{table_name} contains duplicate support-target keys."

    return message


def _passes_thresholds(
    row: Mapping[str, Any],
    thresholds: Mapping[str, float],
) -> bool:
    return (
        float(row["bic_support_fraction"]) >= thresholds["bic_support_fraction"]
        and float(row["flattening_fraction"]) >= thresholds["flattening_fraction"]
        and float(row["segment_boundary_contact_fraction"])
        <= thresholds["maximum_boundary_contact"]
        and float(row["interior_fifteen_percent_fraction"])
        >= thresholds["interior_fraction"]
    )


def synthesize_breakpoint_evidence(
    comparison: pd.DataFrame,
    bootstrap: pd.DataFrame,
) -> pd.DataFrame:
    """Combine model selection and bootstrap diagnostics."""
    comparison_columns = {
        "support_level",
        "target",
        "target_column",
        "primary_curve_shape",
        "cv_improvement_continuous_vs_linear",
        "delta_bic_continuous_vs_linear",
        "continuous_breakpoint_distance",
        "continuous_slope_before",
        "continuous_slope_after",
        "continuous_slope_change",
        "continuous_n_left",
        "continuous_n_right",
    }

    bootstrap_columns = {
        "support_level",
        "target",
        "bootstrap_valid_fraction",
        "breakpoint_distance_median",
        "breakpoint_distance_ci_low",
        "breakpoint_distance_ci_high",
        "slope_change_ci_low",
        "slope_change_ci_high",
        "bic_support_fraction",
        "flattening_fraction",
        "steepening_fraction",
        "segment_boundary_contact_fraction",
        "interior_fifteen_percent_fraction",
    }

    require_columns(
        comparison,
        columns=sorted(comparison_columns),
        table_name="comparison table",
    )

    require_columns(
        bootstrap,
        columns=sorted(bootstrap_columns),
        table_name="bootstrap table",
    )

    require_unique_keys(
        comparison,
        keys=("support_level", "target"),
        table_name="comparison table",
        duplicate_message=_support_target_duplicate_message("comparison table"),
    )

    require_unique_keys(
        bootstrap,
        keys=("support_level", "target"),
        table_name="bootstrap table",
        duplicate_message=_support_target_duplicate_message("bootstrap table"),
    )

    result = comparison.merge(
        bootstrap,
        on=[
            "support_level",
            "target",
        ],
        how="left",
        validate="one_to_one",
        suffixes=(
            "",
            "_bootstrap",
        ),
    )

    duplicate_target_column = "target_column_bootstrap"

    if duplicate_target_column in result.columns:
        has_bootstrap_target = result[duplicate_target_column].notna()

        mismatch = has_bootstrap_target & ~result["target_column"].astype(str).eq(
            result[duplicate_target_column].astype(str)
        )

        if mismatch.any():
            mismatched_rows = result.loc[
                mismatch,
                [
                    "support_level",
                    "target",
                    "target_column",
                    duplicate_target_column,
                ],
            ]

            raise ValueError(
                "Comparison and bootstrap target columns disagree:\n"
                + mismatched_rows.to_string(index=False)
            )

        result = result.drop(
            columns=[
                duplicate_target_column,
            ]
        )

    result = result.copy()

    evidence_classes: list[str] = []
    interpretations: list[str] = []
    reportable: list[bool] = []

    for row in result.to_dict(orient="records"):
        curve_shape = str(row["primary_curve_shape"])

        if curve_shape == "linear":
            evidence_classes.append("linear_preferred")

            interpretations.append(
                "No shell-adjusted continuous "
                "breakpoint supported by both "
                "cross-validation and BIC."
            )

            reportable.append(False)
            continue

        if pd.isna(row["bic_support_fraction"]):
            raise ValueError(
                "A selected segmented combination " "is missing bootstrap diagnostics."
            )

        flattening_fraction = float(row["flattening_fraction"])

        if flattening_fraction < 0.50:
            evidence_classes.append("unstable_steepening_tail")

            interpretations.append(
                "Bootstrap fits predominantly steepen "
                "and are not evidence of the intended "
                "flattening reliability knee."
            )

            reportable.append(False)
            continue

        if _passes_thresholds(
            row,
            STRONG_THRESHOLDS,
        ):
            evidence_classes.append("strong_flattening_knee")

            interpretations.append(
                "Breakpoint, flattening direction and "
                "interior placement are strongly stable "
                "under shell-stratified resampling."
            )

            reportable.append(True)
            continue

        if _passes_thresholds(
            row,
            QUALIFIED_THRESHOLDS,
        ):
            evidence_classes.append("qualified_flattening_knee")

            interpretations.append(
                "Flattening knee is broadly supported, "
                "but model-selection or location "
                "uncertainty remains material."
            )

            reportable.append(True)
            continue

        evidence_classes.append("unstable_segmented_candidate")

        interpretations.append(
            "Segmented point estimate does not remain "
            "sufficiently stable under bootstrap "
            "resampling."
        )

        reportable.append(False)

    result["breakpoint_evidence_class"] = evidence_classes

    result["breakpoint_interpretation"] = interpretations

    result["breakpoint_reportable"] = reportable

    support_order = {support: index for index, support in enumerate(SUPPORT_ORDER)}

    target_order = {target: index for index, target in enumerate(TARGET_ORDER)}

    result["_support_order"] = result["support_level"].map(support_order)

    result["_target_order"] = result["target"].map(target_order)

    return (
        result.sort_values(
            [
                "_support_order",
                "_target_order",
            ]
        )
        .drop(
            columns=[
                "_support_order",
                "_target_order",
            ]
        )
        .reset_index(drop=True)
    )
