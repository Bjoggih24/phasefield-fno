"""Bootstrap shell-adjusted formal-ladder breakpoints."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from phaseops.analysis.formal_ladder_adjusted_breakpoints import (
    SHELLS,
    fit_shell_adjusted_model,
)


def _stable_seed(
    base_seed: int,
    values: Sequence[Any],
) -> int:
    payload = "|".join(str(value) for value in values).encode("utf-8")

    offset = int.from_bytes(
        hashlib.sha256(payload).digest()[:4],
        byteorder="little",
        signed=False,
    )

    return int((base_seed + offset) % (2**32))


def _coefficient(
    names: tuple[str, ...],
    values: np.ndarray,
    name: str,
) -> float:
    mapping = dict(
        zip(
            names,
            values,
            strict=True,
        )
    )

    return float(mapping[name])


def _stratified_resample(
    table: pd.DataFrame,
    *,
    rng: np.random.Generator,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    for shell in SHELLS:
        group = table.loc[table["shell"].astype(str).eq(shell)]

        if group.empty:
            raise ValueError(f"Missing bootstrap shell: {shell}")

        indices = rng.integers(
            0,
            len(group),
            size=len(group),
        )

        frames.append(group.iloc[indices])

    return pd.concat(
        frames,
        ignore_index=True,
    )


def _percentile_interval(
    values: np.ndarray,
    *,
    confidence_level: float,
) -> tuple[float, float]:
    alpha = 0.5 * (1.0 - confidence_level)

    return (
        float(
            np.quantile(
                values,
                alpha,
            )
        ),
        float(
            np.quantile(
                values,
                1.0 - alpha,
            )
        ),
    )


def bootstrap_selected_adjusted_breakpoints(
    trajectories: pd.DataFrame,
    comparison: pd.DataFrame,
    *,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 20260722,
    error_floor: float = 1.0e-12,
    min_segment_size: int = 64,
    max_breakpoint_candidates: int = 128,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bootstrap every combination selected as continuously segmented."""
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive.")

    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly " "between zero and one.")

    required_comparison_columns = {
        "support_level",
        "target",
        "target_column",
        "primary_curve_shape",
    }

    missing = sorted(required_comparison_columns - set(comparison.columns))

    if missing:
        raise ValueError("Comparison table is missing columns: " + ", ".join(missing))

    selected = comparison.loc[
        comparison["primary_curve_shape"] == "continuous_segmented"
    ].copy()

    sample_rows: list[dict[str, Any]] = []

    for selection in selected.itertuples(index=False):
        support_level = str(selection.support_level)

        target_name = str(selection.target)

        target_column = str(selection.target_column)

        group = trajectories.loc[
            trajectories["support_level"].astype(str) == support_level
        ].reset_index(drop=True)

        rng = np.random.default_rng(
            _stable_seed(
                seed,
                (
                    support_level,
                    target_name,
                ),
            )
        )

        for bootstrap_index in range(n_bootstrap):
            sample = _stratified_resample(
                group,
                rng=rng,
            )

            row: dict[str, Any] = {
                "support_level": (support_level),
                "target": target_name,
                "target_column": (target_column),
                "bootstrap_index": (bootstrap_index),
                "valid": False,
            }

            try:
                linear = fit_shell_adjusted_model(
                    sample,
                    target_column=(target_column),
                    model_name="linear",
                    error_floor=error_floor,
                    min_segment_size=(min_segment_size),
                )

                continuous = fit_shell_adjusted_model(
                    sample,
                    target_column=(target_column),
                    model_name="continuous",
                    error_floor=error_floor,
                    min_segment_size=(min_segment_size),
                    max_breakpoint_candidates=(max_breakpoint_candidates),
                )

            except ValueError:
                sample_rows.append(row)
                continue

            slope_before = _coefficient(
                continuous.coefficient_names,
                continuous.coefficients,
                "log1p_distance",
            )

            slope_change = _coefficient(
                continuous.coefficient_names,
                continuous.coefficients,
                "distance_hinge",
            )

            slope_after = slope_before + slope_change

            n_left = int(continuous.n_left if continuous.n_left is not None else 0)

            n_right = int(continuous.n_right if continuous.n_right is not None else 0)

            minimum_side = min(
                n_left,
                n_right,
            )

            row.update(
                {
                    "valid": True,
                    "breakpoint_distance": float(np.expm1(continuous.breakpoint_log1p)),
                    "slope_before": (slope_before),
                    "slope_after": (slope_after),
                    "slope_change": (slope_change),
                    "delta_bic_continuous_vs_linear": (linear.bic - continuous.bic),
                    "n_left": n_left,
                    "n_right": n_right,
                    "minimum_side_count": (minimum_side),
                    "minimum_side_fraction": (minimum_side / len(sample)),
                    "touches_segment_boundary": (minimum_side <= min_segment_size),
                }
            )

            sample_rows.append(row)

    samples = pd.DataFrame(sample_rows)

    summary_rows: list[dict[str, Any]] = []

    for selection in selected.itertuples(index=False):
        support_level = str(selection.support_level)

        target_name = str(selection.target)

        group = samples.loc[
            (samples["support_level"] == support_level)
            & (samples["target"] == target_name)
        ]

        valid = group.loc[group["valid"]].copy()

        summary: dict[str, Any] = {
            "support_level": (support_level),
            "target": target_name,
            "target_column": str(selection.target_column),
            "n_bootstrap_requested": (n_bootstrap),
            "n_bootstrap_valid": int(len(valid)),
            "bootstrap_valid_fraction": float(len(valid) / n_bootstrap),
            "confidence_level": (confidence_level),
            "point_breakpoint_distance": float(
                selection.continuous_breakpoint_distance
            ),
            "point_slope_before": float(selection.continuous_slope_before),
            "point_slope_after": float(selection.continuous_slope_after),
            "point_slope_change": float(selection.continuous_slope_change),
            "point_cv_improvement": float(
                selection.cv_improvement_continuous_vs_linear
            ),
            "point_delta_bic": float(selection.delta_bic_continuous_vs_linear),
            "point_n_left": int(selection.continuous_n_left),
            "point_n_right": int(selection.continuous_n_right),
        }

        if valid.empty:
            summary_rows.append(summary)
            continue

        interval_columns = (
            "breakpoint_distance",
            "slope_before",
            "slope_after",
            "slope_change",
            "delta_bic_continuous_vs_linear",
            "minimum_side_fraction",
        )

        for column in interval_columns:
            values = valid[column].to_numpy(dtype=np.float64)

            lower, upper = _percentile_interval(
                values,
                confidence_level=(confidence_level),
            )

            summary[f"{column}_median"] = float(np.median(values))

            summary[f"{column}_ci_low"] = lower

            summary[f"{column}_ci_high"] = upper

        summary["bic_support_fraction"] = float(
            np.mean(valid["delta_bic_continuous_vs_linear"] >= 2.0)
        )

        summary["flattening_fraction"] = float(np.mean(valid["slope_change"] < 0.0))

        summary["steepening_fraction"] = float(np.mean(valid["slope_change"] > 0.0))

        summary["segment_boundary_contact_fraction"] = float(
            valid["touches_segment_boundary"].mean()
        )

        summary["interior_fifteen_percent_fraction"] = float(
            np.mean(valid["minimum_side_fraction"] >= 0.15)
        )

        summary_rows.append(summary)

    return (
        samples,
        pd.DataFrame(summary_rows),
    )
