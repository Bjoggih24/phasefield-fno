"""Inferential analysis for the formal Allen--Cahn support ladder."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta, rankdata

SUPPORT_LEVELS: tuple[str, ...] = (
    "s0",
    "s1",
    "s2",
    "s3",
)

SHELLS: tuple[str, ...] = (
    "a0",
    "a1",
    "a2",
    "a3",
    "a4",
)

MODEL_NAMES: tuple[str, ...] = (
    "intercept_only",
    "distance_only",
    "support_only",
    "shell_only",
    "distance_plus_support",
    "distance_by_support",
    "support_plus_shell",
    "distance_plus_support_plus_shell",
    "distance_by_support_plus_shell",
)

TARGET_COLUMNS: dict[str, str] = {
    "final_error": ("model_relative_l2_final_seed_mean"),
    "time_mean_error": ("model_relative_l2_mean_seed_mean"),
    "max_over_time_error": ("model_relative_l2_max_seed_mean"),
}

DISTANCE_COLUMN = "support_distance_knn_mean"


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


def exact_binomial_interval(
    successes: int,
    trials: int,
    *,
    confidence_level: float = 0.95,
) -> tuple[float, float]:
    """Return a two-sided Clopper--Pearson binomial interval."""
    if trials <= 0:
        raise ValueError("trials must be positive.")

    if successes < 0 or successes > trials:
        raise ValueError("successes must lie between zero and trials.")

    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between zero and one.")

    alpha = 1.0 - confidence_level

    lower = (
        0.0
        if successes == 0
        else float(
            beta.ppf(
                alpha / 2.0,
                successes,
                trials - successes + 1,
            )
        )
    )

    upper = (
        1.0
        if successes == trials
        else float(
            beta.ppf(
                1.0 - alpha / 2.0,
                successes + 1,
                trials - successes,
            )
        )
    )

    return lower, upper


def _require_columns(
    table: pd.DataFrame,
    columns: Sequence[str],
) -> None:
    if table.empty:
        raise ValueError("Input table must be non-empty.")

    missing = [column for column in columns if column not in table.columns]

    if missing:
        raise ValueError("Input table is missing columns: " + ", ".join(missing))


def add_shared_stratified_folds(
    table: pd.DataFrame,
    *,
    n_splits: int = 5,
    seed: int = 20260719,
) -> pd.DataFrame:
    """Assign physical trajectories to shared folds.

    All support-level versions of one shell trajectory receive
    the same fold. Each shell is split independently so every
    fold contains trajectories from every shell.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be at least two.")

    _require_columns(
        table,
        (
            "shell",
            "trajectory_index",
            "support_level",
        ),
    )

    keys = table[
        [
            "shell",
            "trajectory_index",
        ]
    ].drop_duplicates()

    assignments: list[pd.DataFrame] = []

    for shell, group in keys.groupby(
        "shell",
        sort=True,
    ):
        indices = np.sort(group["trajectory_index"].to_numpy(dtype=np.int64))

        rng = np.random.default_rng(
            _stable_seed(
                seed,
                (shell,),
            )
        )

        shuffled = rng.permutation(indices)

        for fold, values in enumerate(
            np.array_split(
                shuffled,
                n_splits,
            )
        ):
            assignments.append(
                pd.DataFrame(
                    {
                        "shell": shell,
                        "trajectory_index": values,
                        "cv_fold": fold,
                    }
                )
            )

    assignment_table = pd.concat(
        assignments,
        ignore_index=True,
    )

    result = table.merge(
        assignment_table,
        on=[
            "shell",
            "trajectory_index",
        ],
        how="left",
        validate="many_to_one",
    )

    if result["cv_fold"].isna().any():
        raise ValueError("Some trajectories did not receive a fold.")

    fold_cardinality = result.groupby(
        [
            "shell",
            "trajectory_index",
        ]
    )["cv_fold"].nunique()

    if not (fold_cardinality == 1).all():
        raise ValueError("A physical trajectory appears in multiple folds.")

    result["cv_fold"] = result["cv_fold"].astype(int)

    return result


def build_design_matrix(
    table: pd.DataFrame,
    *,
    model_name: str,
) -> tuple[
    np.ndarray,
    tuple[str, ...],
]:
    """Build one fixed-effect reliability design matrix."""
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model name: {model_name}")

    _require_columns(
        table,
        (
            "support_level",
            "shell",
            DISTANCE_COLUMN,
        ),
    )

    distance = np.log1p(table[DISTANCE_COLUMN].to_numpy(dtype=np.float64))

    support_dummies = [
        (table["support_level"].astype(str).eq(level).to_numpy(dtype=np.float64))
        for level in SUPPORT_LEVELS[1:]
    ]

    shell_dummies = [
        (table["shell"].astype(str).eq(shell).to_numpy(dtype=np.float64))
        for shell in SHELLS[1:]
    ]

    columns: list[np.ndarray] = [
        np.ones(
            len(table),
            dtype=np.float64,
        )
    ]

    names: list[str] = ["intercept"]

    distance_models = {
        "distance_only",
        "distance_plus_support",
        "distance_by_support",
        "distance_plus_support_plus_shell",
        "distance_by_support_plus_shell",
    }

    support_models = {
        "support_only",
        "distance_plus_support",
        "distance_by_support",
        "support_plus_shell",
        "distance_plus_support_plus_shell",
        "distance_by_support_plus_shell",
    }

    shell_models = {
        "shell_only",
        "support_plus_shell",
        "distance_plus_support_plus_shell",
        "distance_by_support_plus_shell",
    }

    interaction_models = {
        "distance_by_support",
        "distance_by_support_plus_shell",
    }

    if model_name in distance_models:
        columns.append(distance)
        names.append("log1p_distance")

    if model_name in support_models:
        columns.extend(support_dummies)
        names.extend(f"support_{level}" for level in SUPPORT_LEVELS[1:])

    if model_name in shell_models:
        columns.extend(shell_dummies)
        names.extend(f"shell_{shell}" for shell in SHELLS[1:])

    if model_name in interaction_models:
        columns.extend(distance * dummy for dummy in support_dummies)

        names.extend(f"log1p_distance:support_{level}" for level in SUPPORT_LEVELS[1:])

    return (
        np.column_stack(columns),
        tuple(names),
    )


def compare_reliability_models(
    table: pd.DataFrame,
    *,
    target_columns: Mapping[
        str,
        str,
    ] = TARGET_COLUMNS,
    n_splits: int = 5,
    seed: int = 20260719,
    error_floor: float = 1.0e-12,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    """Cross-validate candidate reliability models."""
    folded = add_shared_stratified_folds(
        table,
        n_splits=n_splits,
        seed=seed,
    )

    summaries: list[dict[str, Any]] = []

    coefficients: list[dict[str, Any]] = []

    for target_name, target_column in target_columns.items():
        _require_columns(
            folded,
            (target_column,),
        )

        target = np.log10(
            np.maximum(
                folded[target_column].to_numpy(dtype=np.float64),
                error_floor,
            )
        )

        for model_name in MODEL_NAMES:
            predictions = np.full(
                len(folded),
                np.nan,
                dtype=np.float64,
            )

            baseline_predictions = np.full(
                len(folded),
                np.nan,
                dtype=np.float64,
            )

            for fold in range(n_splits):
                test_mask = folded["cv_fold"].to_numpy() == fold

                train_mask = ~test_mask

                train_design, names = build_design_matrix(
                    folded.loc[train_mask],
                    model_name=model_name,
                )

                test_design, test_names = build_design_matrix(
                    folded.loc[test_mask],
                    model_name=model_name,
                )

                if names != test_names:
                    raise RuntimeError("Train/test design columns differ.")

                fitted, *_ = np.linalg.lstsq(
                    train_design,
                    target[train_mask],
                    rcond=None,
                )

                predictions[test_mask] = test_design @ fitted

                baseline_predictions[test_mask] = np.mean(target[train_mask])

            residual = target - predictions

            baseline_residual = target - baseline_predictions

            sse = float(np.sum(residual**2))

            baseline_sse = float(np.sum(baseline_residual**2))

            cv_r2 = float("nan")

            if baseline_sse > 0.0:
                cv_r2 = 1.0 - sse / baseline_sse

            full_design, names = build_design_matrix(
                folded,
                model_name=model_name,
            )

            full_coefficients, *_ = np.linalg.lstsq(
                full_design,
                target,
                rcond=None,
            )

            full_residual = target - full_design @ full_coefficients

            full_sse = float(np.sum(full_residual**2))

            n_samples = len(folded)
            n_parameters = full_design.shape[1]

            bic = float(
                n_samples
                * np.log(
                    max(
                        full_sse,
                        np.finfo(np.float64).tiny,
                    )
                    / n_samples
                )
                + n_parameters * np.log(n_samples)
            )

            summaries.append(
                {
                    "target": target_name,
                    "model_name": model_name,
                    "n": n_samples,
                    "n_parameters": (n_parameters),
                    "n_splits": n_splits,
                    "cv_rmse_log10": float(np.sqrt(np.mean(residual**2))),
                    "cv_mae_log10": float(np.mean(np.abs(residual))),
                    "cv_r2_against_intercept": (cv_r2),
                    "full_fit_bic": bic,
                }
            )

            for name, value in zip(
                names,
                full_coefficients,
                strict=True,
            ):
                coefficients.append(
                    {
                        "target": target_name,
                        "model_name": model_name,
                        "coefficient": name,
                        "value": float(value),
                    }
                )

    return (
        pd.DataFrame(summaries),
        pd.DataFrame(coefficients),
    )


def paired_support_bootstrap(
    table: pd.DataFrame,
    *,
    target_columns: Mapping[
        str,
        str,
    ] = TARGET_COLUMNS,
    n_bootstrap: int = 5000,
    confidence_level: float = 0.95,
    seed: int = 20260719,
    error_floor: float = 1.0e-12,
) -> pd.DataFrame:
    """Bootstrap paired trajectory changes between adjacent supports."""
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive.")

    alpha = 0.5 * (1.0 - confidence_level)

    rows: list[dict[str, Any]] = []

    for shell in SHELLS:
        shell_table = table.loc[table["shell"] == shell]

        for previous, current in zip(
            SUPPORT_LEVELS[:-1],
            SUPPORT_LEVELS[1:],
            strict=True,
        ):
            for (
                target_name,
                target_column,
            ) in target_columns.items():
                pivot = shell_table.pivot(
                    index="trajectory_index",
                    columns="support_level",
                    values=target_column,
                ).sort_index()

                previous_values = pivot[previous].to_numpy(dtype=np.float64)

                current_values = pivot[current].to_numpy(dtype=np.float64)

                n = len(pivot)

                point_ratios = (current_values + error_floor) / (
                    previous_values + error_floor
                )

                rng = np.random.default_rng(
                    _stable_seed(
                        seed,
                        (
                            shell,
                            previous,
                            current,
                            target_name,
                        ),
                    )
                )

                estimates = np.empty(
                    (
                        n_bootstrap,
                        2,
                    ),
                    dtype=np.float64,
                )

                for bootstrap_index in range(n_bootstrap):
                    indices = rng.integers(
                        0,
                        n,
                        size=n,
                    )

                    previous_sample = previous_values[indices]

                    current_sample = current_values[indices]

                    sample_ratios = (current_sample + error_floor) / (
                        previous_sample + error_floor
                    )

                    estimates[bootstrap_index] = (
                        np.mean(current_sample) / np.mean(previous_sample),
                        np.median(sample_ratios),
                    )

                lower = np.quantile(
                    estimates,
                    alpha,
                    axis=0,
                )

                upper = np.quantile(
                    estimates,
                    1.0 - alpha,
                    axis=0,
                )

                n_decreased = int(np.count_nonzero(current_values < previous_values))

                fraction_ci_low, fraction_ci_high = exact_binomial_interval(
                    n_decreased,
                    n,
                    confidence_level=confidence_level,
                )

                rows.append(
                    {
                        "shell": shell,
                        "previous_support": (previous),
                        "current_support": (current),
                        "target": target_name,
                        "n_trajectories": n,
                        "mean_error_ratio": float(
                            np.mean(current_values) / np.mean(previous_values)
                        ),
                        "mean_error_ratio_ci_low": float(lower[0]),
                        "mean_error_ratio_ci_high": float(upper[0]),
                        "median_trajectory_ratio": float(np.median(point_ratios)),
                        "median_trajectory_ratio_ci_low": float(lower[1]),
                        "median_trajectory_ratio_ci_high": float(upper[1]),
                        "fraction_error_decreased": float(
                            np.mean(current_values < previous_values)
                        ),
                        "fraction_error_decreased_ci_low": fraction_ci_low,
                        "fraction_error_decreased_ci_high": fraction_ci_high,
                        "fraction_interval_method": "clopper_pearson_exact",
                        "n_bootstrap": n_bootstrap,
                        "confidence_level": confidence_level,
                    }
                )

    return pd.DataFrame(rows)


def _shell_controlled_spearman(
    table: pd.DataFrame,
    *,
    target_column: str,
) -> float:
    distance_ranks: list[np.ndarray] = []

    target_ranks: list[np.ndarray] = []

    for _, group in table.groupby(
        "shell",
        sort=True,
    ):
        distance_ranks.append(
            rankdata(group[DISTANCE_COLUMN].to_numpy(dtype=np.float64))
        )

        target_ranks.append(rankdata(group[target_column].to_numpy(dtype=np.float64)))

    x_values = np.concatenate(distance_ranks)

    y_values = np.concatenate(target_ranks)

    if np.unique(x_values).size < 2 or np.unique(y_values).size < 2:
        return float("nan")

    return float(
        np.corrcoef(
            x_values,
            y_values,
        )[0, 1]
    )


def bootstrap_shell_controlled_correlations(
    table: pd.DataFrame,
    *,
    target_columns: Mapping[
        str,
        str,
    ] = TARGET_COLUMNS,
    n_bootstrap: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 20260719,
) -> pd.DataFrame:
    """Estimate within-shell rank associations."""
    alpha = 0.5 * (1.0 - confidence_level)

    rows: list[dict[str, Any]] = []

    for support_level in SUPPORT_LEVELS:
        support_table = table.loc[table["support_level"] == support_level]

        shell_groups = {
            shell: support_table.loc[support_table["shell"] == shell].reset_index(
                drop=True
            )
            for shell in SHELLS
        }

        for (
            target_name,
            target_column,
        ) in target_columns.items():
            point = _shell_controlled_spearman(
                support_table,
                target_column=(target_column),
            )

            rng = np.random.default_rng(
                _stable_seed(
                    seed,
                    (
                        support_level,
                        target_name,
                    ),
                )
            )

            estimates: list[float] = []

            for _ in range(n_bootstrap):
                sampled_groups = []

                for shell in SHELLS:
                    group = shell_groups[shell]

                    indices = rng.integers(
                        0,
                        len(group),
                        size=len(group),
                    )

                    sampled_groups.append(group.iloc[indices])

                sample = pd.concat(
                    sampled_groups,
                    ignore_index=True,
                )

                estimate = _shell_controlled_spearman(
                    sample,
                    target_column=(target_column),
                )

                if np.isfinite(estimate):
                    estimates.append(estimate)

            estimate_array = np.asarray(
                estimates,
                dtype=np.float64,
            )

            rows.append(
                {
                    "support_level": (support_level),
                    "target": target_name,
                    "n": int(len(support_table)),
                    "shell_controlled_spearman": (point),
                    "ci_low": float(
                        np.quantile(
                            estimate_array,
                            alpha,
                        )
                    ),
                    "ci_high": float(
                        np.quantile(
                            estimate_array,
                            1.0 - alpha,
                        )
                    ),
                    "n_bootstrap_valid": int(len(estimate_array)),
                }
            )

    return pd.DataFrame(rows)
