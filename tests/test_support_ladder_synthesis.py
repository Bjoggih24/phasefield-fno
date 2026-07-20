"""Tests for final support-ladder evidence synthesis."""

from __future__ import annotations

import pandas as pd
import pytest

from phaseops.analysis.support_ladder.synthesis import (
    synthesize_breakpoint_evidence,
)


def _comparison_fixture() -> pd.DataFrame:
    rows = []

    for support, shape, slope_change in (
        (
            "s0",
            "continuous_segmented",
            -0.8,
        ),
        (
            "s1",
            "continuous_segmented",
            -0.5,
        ),
        (
            "s2",
            "continuous_segmented",
            0.4,
        ),
        (
            "s3",
            "linear",
            0.2,
        ),
    ):
        rows.append(
            {
                "support_level": support,
                "target": "final_error",
                "target_column": "error",
                "primary_curve_shape": shape,
                "cv_improvement_continuous_vs_linear": 0.01,
                "delta_bic_continuous_vs_linear": 10.0,
                "continuous_breakpoint_distance": 5.0,
                "continuous_slope_before": 1.0,
                "continuous_slope_after": (1.0 + slope_change),
                "continuous_slope_change": slope_change,
                "continuous_n_left": 400,
                "continuous_n_right": 240,
            }
        )

    return pd.DataFrame(rows)


def _bootstrap_fixture() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "support_level": "s0",
                "target": "final_error",
                "bootstrap_valid_fraction": 1.0,
                "breakpoint_distance_median": 5.0,
                "breakpoint_distance_ci_low": 3.0,
                "breakpoint_distance_ci_high": 7.0,
                "slope_change_ci_low": -1.0,
                "slope_change_ci_high": -0.5,
                "bic_support_fraction": 0.99,
                "flattening_fraction": 1.0,
                "steepening_fraction": 0.0,
                "segment_boundary_contact_fraction": 0.0,
                "interior_fifteen_percent_fraction": 1.0,
                "target_column": "error",
            },
            {
                "support_level": "s1",
                "target": "final_error",
                "bootstrap_valid_fraction": 1.0,
                "breakpoint_distance_median": 7.0,
                "breakpoint_distance_ci_low": 2.0,
                "breakpoint_distance_ci_high": 11.0,
                "slope_change_ci_low": -0.8,
                "slope_change_ci_high": 0.1,
                "bic_support_fraction": 0.80,
                "flattening_fraction": 0.95,
                "steepening_fraction": 0.05,
                "segment_boundary_contact_fraction": 0.0,
                "interior_fifteen_percent_fraction": 0.95,
                "target_column": "error",
            },
            {
                "support_level": "s2",
                "target": "final_error",
                "bootstrap_valid_fraction": 1.0,
                "breakpoint_distance_median": 15.0,
                "breakpoint_distance_ci_low": 1.0,
                "breakpoint_distance_ci_high": 20.0,
                "slope_change_ci_low": 0.1,
                "slope_change_ci_high": 0.8,
                "bic_support_fraction": 0.60,
                "flattening_fraction": 0.02,
                "steepening_fraction": 0.98,
                "segment_boundary_contact_fraction": 0.60,
                "interior_fifteen_percent_fraction": 0.05,
                "target_column": "error",
            },
        ]
    )


def test_synthesis_assigns_expected_evidence_classes() -> None:
    result = synthesize_breakpoint_evidence(
        _comparison_fixture(),
        _bootstrap_fixture(),
    ).set_index("support_level")

    assert (
        result.loc[
            "s0",
            "breakpoint_evidence_class",
        ]
        == "strong_flattening_knee"
    )

    assert (
        result.loc[
            "s1",
            "breakpoint_evidence_class",
        ]
        == "qualified_flattening_knee"
    )

    assert (
        result.loc[
            "s2",
            "breakpoint_evidence_class",
        ]
        == "unstable_steepening_tail"
    )

    assert (
        result.loc[
            "s3",
            "breakpoint_evidence_class",
        ]
        == "linear_preferred"
    )

    assert "target_column_bootstrap" not in result.columns


def test_selected_segment_requires_bootstrap_results() -> None:
    incomplete = _bootstrap_fixture().loc[
        lambda table: (table["support_level"] != "s1")
    ]

    with pytest.raises(
        ValueError,
        match="missing bootstrap",
    ):
        synthesize_breakpoint_evidence(
            _comparison_fixture(),
            incomplete,
        )
