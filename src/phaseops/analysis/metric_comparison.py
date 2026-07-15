"""Statistical comparison utilities for support-geometry candidates."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import rankdata

Array = NDArray[np.float64]


SUPPORT_DIAGNOSTIC_COLUMNS: dict[str, str] = {
    "raw_nn": "support_distance_nn",
    "raw_knn_mean": "support_distance_knn_mean",
    "normalized_nn": "support_score_nn",
    "normalized_knn_mean": "support_score_knn_mean",
}


DIRECT_FEATURE_BASELINES: dict[str, str] = {
    "direct_hf_ratio": "hf_ratio",
    "direct_spectral_k95": "spectral_k95",
}


PRIMARY_DIAGNOSTIC_NAMES: tuple[str, ...] = (
    "raw_nn",
    "raw_knn_mean",
    "direct_feature",
)


def _require_columns(
    table: pd.DataFrame,
    *,
    columns: Iterable[str],
    table_name: str,
) -> None:
    """Require a non-empty table with all named columns."""
    if table.empty:
        raise ValueError(f"{table_name} must be non-empty.")

    required = tuple(columns)
    missing = [column for column in required if column not in table.columns]

    if missing:
        raise ValueError(
            f"{table_name} is missing required columns: " + ", ".join(missing)
        )


def _finite_pairs(
    x: Sequence[float] | NDArray[np.floating],
    y: Sequence[float] | NDArray[np.floating],
) -> tuple[Array, Array]:
    """Return paired finite floating-point values."""
    x_values = np.asarray(
        x,
        dtype=np.float64,
    )
    y_values = np.asarray(
        y,
        dtype=np.float64,
    )

    if x_values.ndim != 1 or y_values.ndim != 1:
        raise ValueError("Paired values must be one-dimensional.")

    if x_values.shape != y_values.shape:
        raise ValueError("Paired values must have identical shapes.")

    finite = np.isfinite(x_values) & np.isfinite(y_values)

    return (
        x_values[finite],
        y_values[finite],
    )


def _stable_seed(
    base_seed: int,
    values: Sequence[Any],
) -> int:
    """Derive a deterministic NumPy seed from group identifiers."""
    payload = "|".join(str(value) for value in values).encode("utf-8")

    digest = hashlib.sha256(payload).digest()

    offset = int.from_bytes(
        digest[:4],
        byteorder="little",
        signed=False,
    )

    return int((base_seed + offset) % (2**32))


def build_metric_long_table(
    candidate_table: pd.DataFrame,
    *,
    error_column: str,
) -> pd.DataFrame:
    """Convert the wide candidate table into one diagnostic per row.

    Support-based candidates contribute raw nearest-neighbor,
    raw mean-k-nearest, normalized nearest-neighbor, and normalized
    mean-k-nearest diagnostics.

    Direct high-frequency ratio and spectral-k95 baselines are added
    once per model, evaluation trajectory, and optional model seed.
    """
    base_columns = [
        "method",
        "equation",
        "eval_dataset",
        "training_support",
        "trajectory_index",
        "ic_kind",
        "feature_set",
        "support_conditioning",
        "support_reference_family",
        error_column,
    ]

    optional_identity_columns = [
        column
        for column in (
            "seed",
            "n_model_seeds",
        )
        if column in candidate_table.columns
    ]

    _require_columns(
        candidate_table,
        columns=(
            *base_columns,
            *SUPPORT_DIAGNOSTIC_COLUMNS.values(),
            *DIRECT_FEATURE_BASELINES.values(),
        ),
        table_name="metric candidate table",
    )

    candidate_key_columns = [
        "method",
        "eval_dataset",
        "trajectory_index",
        "feature_set",
        "support_conditioning",
        *optional_identity_columns,
    ]

    duplicated = candidate_table.duplicated(
        candidate_key_columns,
        keep=False,
    )

    if duplicated.any():
        duplicate_rows = candidate_table.loc[
            duplicated,
            candidate_key_columns,
        ]

        raise ValueError(
            "Metric candidate table contains duplicate keys:\n"
            + duplicate_rows.to_string(index=False)
        )

    support_identity_columns = [
        "method",
        "equation",
        "eval_dataset",
        "training_support",
        "trajectory_index",
        "ic_kind",
        "feature_set",
        "support_conditioning",
        "support_reference_family",
        *optional_identity_columns,
        error_column,
    ]

    frames: list[pd.DataFrame] = []

    for (
        diagnostic_name,
        source_column,
    ) in SUPPORT_DIAGNOSTIC_COLUMNS.items():
        frame = candidate_table[support_identity_columns + [source_column]].copy()

        frame = frame.rename(
            columns={
                error_column: "rollout_error",
                source_column: "diagnostic_value",
            }
        )

        frame["diagnostic_name"] = diagnostic_name

        frame["metric_source"] = "support"

        frame["candidate_name"] = (
            frame["feature_set"].astype(str)
            + "__"
            + frame["support_conditioning"].astype(str)
        )

        frames.append(frame)

    canonical = candidate_table.loc[
        (candidate_table["feature_set"] == "full")
        & (candidate_table["support_conditioning"] == "global")
    ].copy()

    direct_key_columns = [
        "method",
        "eval_dataset",
        "trajectory_index",
        *optional_identity_columns,
    ]

    if canonical.empty:
        raise ValueError(
            "Direct feature baselines require " "the full/global candidate rows."
        )

    canonical_duplicates = canonical.duplicated(
        direct_key_columns,
        keep=False,
    )

    if canonical_duplicates.any():
        duplicate_rows = canonical.loc[
            canonical_duplicates,
            direct_key_columns,
        ]

        raise ValueError(
            "Canonical full/global rows contain "
            "duplicate direct-feature keys:\n" + duplicate_rows.to_string(index=False)
        )

    direct_identity_columns = [
        "method",
        "equation",
        "eval_dataset",
        "training_support",
        "trajectory_index",
        "ic_kind",
        *optional_identity_columns,
        error_column,
    ]

    for (
        candidate_name,
        source_column,
    ) in DIRECT_FEATURE_BASELINES.items():
        frame = canonical[direct_identity_columns + [source_column]].copy()

        frame = frame.rename(
            columns={
                error_column: "rollout_error",
                source_column: "diagnostic_value",
            }
        )

        frame["feature_set"] = candidate_name
        frame["support_conditioning"] = "direct"
        frame["support_reference_family"] = "not_applicable"
        frame["diagnostic_name"] = "direct_feature"
        frame["metric_source"] = "direct"
        frame["candidate_name"] = candidate_name

        frames.append(frame)

    result = pd.concat(
        frames,
        ignore_index=True,
    )

    result["candidate_key"] = (
        result["candidate_name"].astype(str)
        + "__"
        + result["diagnostic_name"].astype(str)
    )

    sort_columns = [
        "method",
        "eval_dataset",
        "trajectory_index",
        *optional_identity_columns,
        "candidate_key",
    ]

    return result.sort_values(sort_columns).reset_index(drop=True)


def spearman_correlation(
    x: Sequence[float] | NDArray[np.floating],
    y: Sequence[float] | NDArray[np.floating],
    *,
    min_samples: int = 8,
) -> float:
    """Compute Spearman correlation with degeneracy handling."""
    if min_samples < 2:
        raise ValueError("min_samples must be at least two.")

    x_values, y_values = _finite_pairs(
        x,
        y,
    )

    if x_values.size < min_samples:
        return float("nan")

    if np.unique(x_values).size < 2 or np.unique(y_values).size < 2:
        return float("nan")

    x_ranks = rankdata(
        x_values,
        method="average",
    )

    y_ranks = rankdata(
        y_values,
        method="average",
    )

    correlation = np.corrcoef(
        x_ranks,
        y_ranks,
    )[0, 1]

    return float(
        np.clip(
            correlation,
            -1.0,
            1.0,
        )
    )


def bootstrap_spearman_interval(
    x: Sequence[float] | NDArray[np.floating],
    y: Sequence[float] | NDArray[np.floating],
    *,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 0,
    min_samples: int = 8,
) -> dict[str, float | int]:
    """Estimate a percentile bootstrap interval for Spearman correlation."""
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive.")

    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly " "between zero and one.")

    x_values, y_values = _finite_pairs(
        x,
        y,
    )

    point = spearman_correlation(
        x_values,
        y_values,
        min_samples=min_samples,
    )

    result: dict[str, float | int] = {
        "n": int(x_values.size),
        "spearman_rho": point,
        "spearman_ci_low": float("nan"),
        "spearman_ci_high": float("nan"),
        "n_bootstrap_valid": 0,
    }

    if not np.isfinite(point):
        return result

    rng = np.random.default_rng(seed)
    estimates: list[float] = []

    for _ in range(n_bootstrap):
        indices = rng.integers(
            0,
            x_values.size,
            size=x_values.size,
        )

        estimate = spearman_correlation(
            x_values[indices],
            y_values[indices],
            min_samples=min_samples,
        )

        if np.isfinite(estimate):
            estimates.append(estimate)

    if not estimates:
        return result

    alpha = 0.5 * (1.0 - confidence_level)

    estimate_array = np.asarray(
        estimates,
        dtype=np.float64,
    )

    result["spearman_ci_low"] = float(
        np.quantile(
            estimate_array,
            alpha,
        )
    )

    result["spearman_ci_high"] = float(
        np.quantile(
            estimate_array,
            1.0 - alpha,
        )
    )

    result["n_bootstrap_valid"] = int(estimate_array.size)

    return result


def summarize_correlations(
    metric_table: pd.DataFrame,
    *,
    group_columns: Sequence[str],
    min_samples: int = 8,
    n_bootstrap: int = 0,
    confidence_level: float = 0.95,
    bootstrap_seed: int = 0,
) -> pd.DataFrame:
    """Summarize diagnostic-error correlations by arbitrary groups."""
    _require_columns(
        metric_table,
        columns=(
            *group_columns,
            "diagnostic_value",
            "rollout_error",
        ),
        table_name="metric long table",
    )

    if n_bootstrap < 0:
        raise ValueError("n_bootstrap must be nonnegative.")

    rows: list[dict[str, Any]] = []

    grouped = metric_table.groupby(
        list(group_columns),
        dropna=False,
        sort=True,
    )

    for raw_key, group in grouped:
        key = raw_key if isinstance(raw_key, tuple) else (raw_key,)

        row = dict(
            zip(
                group_columns,
                key,
                strict=True,
            )
        )

        x_values = group["diagnostic_value"].to_numpy(dtype=np.float64)

        y_values = group["rollout_error"].to_numpy(dtype=np.float64)

        finite = np.isfinite(x_values) & np.isfinite(y_values)

        row["n_total"] = int(len(group))
        row["n_finite"] = int(np.sum(finite))
        row["finite_fraction"] = float(np.mean(finite))

        row["n_unique_diagnostic"] = int(np.unique(x_values[finite]).size)

        row["n_unique_error"] = int(np.unique(y_values[finite]).size)

        if n_bootstrap > 0:
            interval = bootstrap_spearman_interval(
                x_values,
                y_values,
                n_bootstrap=n_bootstrap,
                confidence_level=(confidence_level),
                seed=_stable_seed(
                    bootstrap_seed,
                    key,
                ),
                min_samples=min_samples,
            )

            row.update(interval)

        else:
            row["n"] = row["n_finite"]

            row["spearman_rho"] = spearman_correlation(
                x_values,
                y_values,
                min_samples=min_samples,
            )

            row["spearman_ci_low"] = float("nan")

            row["spearman_ci_high"] = float("nan")

            row["n_bootstrap_valid"] = 0

        rows.append(row)

    return pd.DataFrame(rows)


def cross_validated_log_linear_prediction(
    diagnostic: Sequence[float] | NDArray[np.floating],
    error: Sequence[float] | NDArray[np.floating],
    *,
    n_splits: int = 5,
    seed: int = 0,
    min_samples: int = 15,
    error_floor: float = 1.0e-12,
) -> dict[str, float | int]:
    """Cross-validate a log-error model using log-one-plus distance.

    The model is

        log10(error)
        =
        intercept
        +
        slope * log1p(diagnostic).

    It is compared with a fold-specific median-log-error baseline.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be at least two.")

    if min_samples < 2:
        raise ValueError("min_samples must be at least two.")

    if error_floor <= 0.0:
        raise ValueError("error_floor must be positive.")

    x_values, y_values = _finite_pairs(
        diagnostic,
        error,
    )

    n_samples = int(x_values.size)

    empty_result: dict[str, float | int] = {
        "n": n_samples,
        "n_splits": 0,
        "cv_mae_log10": float("nan"),
        "cv_rmse_log10": float("nan"),
        "baseline_mae_log10": float("nan"),
        "baseline_rmse_log10": float("nan"),
        "mae_improvement_log10": float("nan"),
        "rmse_improvement_log10": float("nan"),
        "cv_r2_against_baseline": float("nan"),
    }

    if n_samples < max(
        min_samples,
        2 * n_splits,
    ):
        return empty_result

    if np.any(x_values < 0.0):
        raise ValueError("Diagnostic values must be nonnegative " "for log1p fitting.")

    if np.unique(x_values).size < 2 or np.unique(y_values).size < 2:
        return empty_result

    x_transformed = np.log1p(x_values)

    y_transformed = np.log10(
        np.maximum(
            y_values,
            error_floor,
        )
    )

    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n_samples)
    folds = np.array_split(
        permutation,
        n_splits,
    )

    predictions = np.empty(
        n_samples,
        dtype=np.float64,
    )

    baseline_predictions = np.empty(
        n_samples,
        dtype=np.float64,
    )

    all_indices = np.arange(
        n_samples,
        dtype=np.int64,
    )

    for test_indices in folds:
        train_mask = np.ones(
            n_samples,
            dtype=bool,
        )
        train_mask[test_indices] = False
        train_indices = all_indices[train_mask]

        design = np.column_stack(
            [
                np.ones(
                    train_indices.size,
                    dtype=np.float64,
                ),
                x_transformed[train_indices],
            ]
        )

        coefficients, *_ = np.linalg.lstsq(
            design,
            y_transformed[train_indices],
            rcond=None,
        )

        predictions[test_indices] = (
            coefficients[0] + coefficients[1] * x_transformed[test_indices]
        )

        baseline_predictions[test_indices] = np.median(y_transformed[train_indices])

    residuals = y_transformed - predictions

    baseline_residuals = y_transformed - baseline_predictions

    mae = float(np.mean(np.abs(residuals)))

    rmse = float(np.sqrt(np.mean(residuals**2)))

    baseline_mae = float(np.mean(np.abs(baseline_residuals)))

    baseline_rmse = float(np.sqrt(np.mean(baseline_residuals**2)))

    baseline_sse = float(np.sum(baseline_residuals**2))

    cv_r2 = float("nan")

    if baseline_sse > 0.0:
        cv_r2 = 1.0 - float(np.sum(residuals**2)) / baseline_sse

    return {
        "n": n_samples,
        "n_splits": n_splits,
        "cv_mae_log10": mae,
        "cv_rmse_log10": rmse,
        "baseline_mae_log10": baseline_mae,
        "baseline_rmse_log10": baseline_rmse,
        "mae_improvement_log10": (baseline_mae - mae),
        "rmse_improvement_log10": (baseline_rmse - rmse),
        "cv_r2_against_baseline": cv_r2,
    }


def summarize_predictive_cv(
    metric_table: pd.DataFrame,
    *,
    group_columns: Sequence[str],
    shared_fold_columns: Sequence[str],
    n_splits: int = 5,
    seed: int = 0,
    min_samples: int = 15,
    error_floor: float = 1.0e-12,
) -> pd.DataFrame:
    """Compute deterministic grouped cross-validation summaries."""
    _require_columns(
        metric_table,
        columns=(
            *group_columns,
            *shared_fold_columns,
            "trajectory_index",
            "diagnostic_value",
            "rollout_error",
        ),
        table_name="metric long table",
    )

    rows: list[dict[str, Any]] = []

    grouped = metric_table.groupby(
        list(group_columns),
        dropna=False,
        sort=True,
    )

    for raw_key, group in grouped:
        key = raw_key if isinstance(raw_key, tuple) else (raw_key,)

        row = dict(
            zip(
                group_columns,
                key,
                strict=True,
            )
        )

        ordered = group.sort_values("trajectory_index")

        shared_values = tuple(ordered[column].iloc[0] for column in shared_fold_columns)

        summary = cross_validated_log_linear_prediction(
            ordered["diagnostic_value"].to_numpy(dtype=np.float64),
            ordered["rollout_error"].to_numpy(dtype=np.float64),
            n_splits=n_splits,
            seed=_stable_seed(
                seed,
                shared_values,
            ),
            min_samples=min_samples,
            error_floor=error_floor,
        )

        row.update(summary)
        rows.append(row)

    return pd.DataFrame(rows)


def reliability_bin_table(
    metric_table: pd.DataFrame,
    *,
    group_columns: Sequence[str],
    n_bins: int = 5,
    min_samples: int = 10,
) -> pd.DataFrame:
    """Create quantile-binned diagnostic-error summaries."""
    if n_bins < 2:
        raise ValueError("n_bins must be at least two.")

    if min_samples < 2:
        raise ValueError("min_samples must be at least two.")

    _require_columns(
        metric_table,
        columns=(
            *group_columns,
            "diagnostic_value",
            "rollout_error",
        ),
        table_name="metric long table",
    )

    rows: list[dict[str, Any]] = []

    grouped = metric_table.groupby(
        list(group_columns),
        dropna=False,
        sort=True,
    )

    for raw_key, group in grouped:
        key = raw_key if isinstance(raw_key, tuple) else (raw_key,)

        finite = group.loc[
            (
                np.isfinite(group["diagnostic_value"])
                & np.isfinite(group["rollout_error"])
            ),
            [
                "diagnostic_value",
                "rollout_error",
            ],
        ].copy()

        if len(finite) < min_samples:
            continue

        if finite["diagnostic_value"].nunique() < 2:
            continue

        finite["reliability_bin"] = pd.qcut(
            finite["diagnostic_value"],
            q=n_bins,
            duplicates="drop",
        )

        grouped_bins = finite.groupby(
            "reliability_bin",
            observed=True,
            sort=True,
        )

        realized_bins = grouped_bins.ngroups

        for (
            bin_index,
            (_, bin_frame),
        ) in enumerate(grouped_bins):
            row = dict(
                zip(
                    group_columns,
                    key,
                    strict=True,
                )
            )

            row.update(
                {
                    "bin_index": bin_index,
                    "n_bins_requested": n_bins,
                    "n_bins_realized": (realized_bins),
                    "n": int(len(bin_frame)),
                    "diagnostic_min": float(bin_frame["diagnostic_value"].min()),
                    "diagnostic_max": float(bin_frame["diagnostic_value"].max()),
                    "diagnostic_median": float(bin_frame["diagnostic_value"].median()),
                    "error_mean": float(bin_frame["rollout_error"].mean()),
                    "error_median": float(bin_frame["rollout_error"].median()),
                    "error_q25": float(bin_frame["rollout_error"].quantile(0.25)),
                    "error_q75": float(bin_frame["rollout_error"].quantile(0.75)),
                }
            )

            rows.append(row)

    return pd.DataFrame(rows)


def aggregate_candidate_rankings(
    correlations: pd.DataFrame,
    predictive_cv: pd.DataFrame,
    *,
    candidate_columns: Sequence[str],
) -> pd.DataFrame:
    """Aggregate method-level evidence into a candidate ranking."""
    correlation_columns = [
        *candidate_columns,
        "method",
        "spearman_rho",
        "spearman_ci_low",
        "spearman_ci_high",
        "finite_fraction",
    ]

    cv_columns = [
        *candidate_columns,
        "method",
        "mae_improvement_log10",
        "rmse_improvement_log10",
        "cv_r2_against_baseline",
    ]

    _require_columns(
        correlations,
        columns=correlation_columns,
        table_name="correlation table",
    )

    _require_columns(
        predictive_cv,
        columns=cv_columns,
        table_name="predictive CV table",
    )

    merged = correlations[correlation_columns].merge(
        predictive_cv[cv_columns],
        on=[
            *candidate_columns,
            "method",
        ],
        how="inner",
        validate="one_to_one",
    )

    merged["spearman_ci_width"] = merged["spearman_ci_high"] - merged["spearman_ci_low"]

    grouped = merged.groupby(
        list(candidate_columns),
        dropna=False,
        sort=True,
    )

    ranking = grouped.agg(
        n_methods=(
            "method",
            "nunique",
        ),
        mean_spearman=(
            "spearman_rho",
            "mean",
        ),
        median_spearman=(
            "spearman_rho",
            "median",
        ),
        min_spearman=(
            "spearman_rho",
            "min",
        ),
        max_spearman=(
            "spearman_rho",
            "max",
        ),
        std_spearman=(
            "spearman_rho",
            "std",
        ),
        mean_spearman_ci_width=(
            "spearman_ci_width",
            "mean",
        ),
        mean_finite_fraction=(
            "finite_fraction",
            "mean",
        ),
        mean_mae_improvement_log10=(
            "mae_improvement_log10",
            "mean",
        ),
        min_mae_improvement_log10=(
            "mae_improvement_log10",
            "min",
        ),
        mean_rmse_improvement_log10=(
            "rmse_improvement_log10",
            "mean",
        ),
        mean_cv_r2=(
            "cv_r2_against_baseline",
            "mean",
        ),
        min_cv_r2=(
            "cv_r2_against_baseline",
            "min",
        ),
    ).reset_index()

    ranking = ranking.sort_values(
        [
            "mean_spearman",
            "min_spearman",
            "mean_mae_improvement_log10",
        ],
        ascending=[
            False,
            False,
            False,
        ],
        na_position="last",
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "rank",
        np.arange(
            1,
            len(ranking) + 1,
        ),
    )

    return ranking


def aggregate_correlation_rankings(
    correlations: pd.DataFrame,
    *,
    candidate_columns: Sequence[str],
) -> pd.DataFrame:
    """Rank candidates from correlation evidence across subgroups."""
    _require_columns(
        correlations,
        columns=(
            *candidate_columns,
            "spearman_rho",
        ),
        table_name="correlation table",
    )

    grouped = correlations.groupby(
        list(candidate_columns),
        dropna=False,
        sort=True,
    )

    ranking = grouped.agg(
        n_groups=(
            "spearman_rho",
            "count",
        ),
        mean_spearman=(
            "spearman_rho",
            "mean",
        ),
        median_spearman=(
            "spearman_rho",
            "median",
        ),
        min_spearman=(
            "spearman_rho",
            "min",
        ),
        max_spearman=(
            "spearman_rho",
            "max",
        ),
        std_spearman=(
            "spearman_rho",
            "std",
        ),
    ).reset_index()

    ranking = ranking.sort_values(
        [
            "mean_spearman",
            "min_spearman",
        ],
        ascending=[
            False,
            False,
        ],
        na_position="last",
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "rank",
        np.arange(
            1,
            len(ranking) + 1,
        ),
    )

    return ranking


def summarize_seed_stability(
    seed_correlations: pd.DataFrame,
    *,
    candidate_columns: Sequence[str],
) -> pd.DataFrame:
    """Summarize candidate-correlation variation across model seeds."""
    _require_columns(
        seed_correlations,
        columns=(
            *candidate_columns,
            "method",
            "seed",
            "spearman_rho",
        ),
        table_name="seed correlation table",
    )

    grouped = seed_correlations.groupby(
        [
            "method",
            *candidate_columns,
        ],
        dropna=False,
        sort=True,
    )

    result = grouped.agg(
        n_seeds=(
            "seed",
            "nunique",
        ),
        mean_seed_spearman=(
            "spearman_rho",
            "mean",
        ),
        std_seed_spearman=(
            "spearman_rho",
            "std",
        ),
        min_seed_spearman=(
            "spearman_rho",
            "min",
        ),
        max_seed_spearman=(
            "spearman_rho",
            "max",
        ),
    ).reset_index()

    result["seed_spearman_range"] = (
        result["max_seed_spearman"] - result["min_seed_spearman"]
    )

    return result
