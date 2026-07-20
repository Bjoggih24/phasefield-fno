"""Curve-shape analysis for the formal Allen--Cahn support ladder."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from phaseops.analysis.failure_cliff import (
    summarize_failure_boundaries,
)

SUPPORT_LEVELS: tuple[str, ...] = (
    "s0",
    "s1",
    "s2",
    "s3",
)

TARGET_COLUMNS: dict[str, str] = {
    "final_error": ("model_relative_l2_final_seed_mean"),
    "time_mean_error": ("model_relative_l2_mean_seed_mean"),
    "max_over_time_error": ("model_relative_l2_max_seed_mean"),
}

DISTANCE_COLUMN = "support_distance_knn_mean"


def summarize_formal_ladder_breakpoints(
    table: pd.DataFrame,
    *,
    target_columns: Mapping[str, str] = TARGET_COLUMNS,
    support_levels: Sequence[str] = SUPPORT_LEVELS,
    n_splits: int = 5,
    seed: int = 20260720,
    error_floor: float = 1.0e-12,
    min_segment_size: int = 64,
) -> pd.DataFrame:
    """Compare linear and breakpoint models for every support level."""
    required_columns = {
        "support_level",
        DISTANCE_COLUMN,
        *target_columns.values(),
    }

    missing = sorted(required_columns - set(table.columns))

    if missing:
        raise ValueError(
            "Formal-ladder table is missing columns: " + ", ".join(missing)
        )

    if table.empty:
        raise ValueError("Formal-ladder table must be non-empty.")

    observed_supports = set(table["support_level"].astype(str).unique())

    expected_supports = set(support_levels)

    if observed_supports != expected_supports:
        raise ValueError(
            "Unexpected formal-ladder support levels: "
            f"observed={sorted(observed_supports)}, "
            f"expected={sorted(expected_supports)}."
        )

    frames: list[pd.DataFrame] = []

    for target_index, (
        target_name,
        target_column,
    ) in enumerate(target_columns.items()):
        result = summarize_failure_boundaries(
            table,
            group_columns=("support_level",),
            distance_column=DISTANCE_COLUMN,
            error_column=target_column,
            n_bootstrap=0,
            n_splits=n_splits,
            seed=(seed + 10_000 * target_index),
            error_floor=error_floor,
            min_segment_size=min_segment_size,
        )

        result.insert(
            1,
            "target",
            target_name,
        )

        result.insert(
            2,
            "target_column",
            target_column,
        )

        frames.append(result)

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    if not combined["fit_available"].all():
        failed = combined.loc[
            ~combined["fit_available"],
            [
                "support_level",
                "target",
            ],
        ]

        raise ValueError(
            "Breakpoint fitting failed for:\n" + failed.to_string(index=False)
        )

    combined["cv_delta_continuous_minus_linear"] = (
        combined["cv_rmse_log10_continuous"] - combined["cv_rmse_log10_linear"]
    )

    combined["cv_delta_threshold_minus_linear"] = (
        combined["cv_rmse_log10_threshold"] - combined["cv_rmse_log10_linear"]
    )

    combined["continuous_supported_by_cv_and_bic"] = (
        combined["cv_improvement_continuous_vs_linear"] > 0.0
    ) & (combined["delta_bic_continuous_vs_linear"] >= 2.0)

    combined["primary_curve_shape"] = np.where(
        combined["continuous_supported_by_cv_and_bic"],
        "continuous_segmented",
        "linear",
    )

    support_order = {support: index for index, support in enumerate(support_levels)}

    target_order = {target: index for index, target in enumerate(target_columns)}

    combined["_support_order"] = combined["support_level"].map(support_order)

    combined["_target_order"] = combined["target"].map(target_order)

    combined = (
        combined.sort_values(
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

    return combined
