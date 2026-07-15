"""Failure-boundary models for support-distance reliability curves."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

Array = NDArray[np.float64]
Fit = dict[str, float | int]


def _stable_seed(
    base_seed: int,
    values: Sequence[Any],
) -> int:
    payload = "|".join(str(value) for value in values).encode("utf-8")

    offset = int.from_bytes(
        hashlib.sha256(payload).digest()[:4],
        "little",
    )

    return int((base_seed + offset) % (2**32))


def _paired_values(
    distance: Sequence[float] | NDArray[np.floating],
    error: Sequence[float] | NDArray[np.floating],
    *,
    error_floor: float,
) -> tuple[Array, Array, Array, Array]:
    """Return finite raw values and their log transforms."""
    if error_floor <= 0.0:
        raise ValueError("error_floor must be positive.")

    raw_distance = np.asarray(
        distance,
        dtype=np.float64,
    )

    raw_error = np.asarray(
        error,
        dtype=np.float64,
    )

    if (
        raw_distance.ndim != 1
        or raw_error.ndim != 1
        or raw_distance.shape != raw_error.shape
    ):
        raise ValueError("distance and error must be paired " "one-dimensional arrays.")

    finite = np.isfinite(raw_distance) & np.isfinite(raw_error)

    raw_distance = raw_distance[finite]
    raw_error = raw_error[finite]

    if np.any(raw_distance < 0.0) or np.any(raw_error < 0.0):
        raise ValueError("distance and error must be nonnegative.")

    transformed_distance = np.log1p(raw_distance)

    transformed_error = np.log10(
        np.maximum(
            raw_error,
            error_floor,
        )
    )

    return (
        raw_distance,
        raw_error,
        transformed_distance,
        transformed_error,
    )


def _least_squares(
    design: Array,
    target: Array,
) -> tuple[Array, float]:
    coefficients, *_ = np.linalg.lstsq(
        design,
        target,
        rcond=None,
    )

    residuals = target - design @ coefficients

    return (
        coefficients.astype(np.float64),
        float(np.sum(residuals**2)),
    )


def _bic(
    sse: float,
    n_samples: int,
    n_parameters: int,
) -> float:
    safe_sse = max(
        float(sse),
        np.finfo(np.float64).tiny,
    )

    return float(
        n_samples * np.log(safe_sse / n_samples) + n_parameters * np.log(n_samples)
    )


def _candidate_breakpoints(
    transformed_distance: Array,
    *,
    min_segment_size: int,
) -> Array:
    if min_segment_size < 2:
        raise ValueError("min_segment_size must be at least two.")

    unique_values = np.unique(transformed_distance)

    if unique_values.size < 3:
        return np.empty(
            0,
            dtype=np.float64,
        )

    midpoints = 0.5 * (unique_values[:-1] + unique_values[1:])

    valid = [
        breakpoint
        for breakpoint in midpoints
        if np.sum(transformed_distance <= breakpoint) >= min_segment_size
        and np.sum(transformed_distance > breakpoint) >= min_segment_size
    ]

    return np.asarray(
        valid,
        dtype=np.float64,
    )


def fit_linear(
    distance: Sequence[float] | NDArray[np.floating],
    error: Sequence[float] | NDArray[np.floating],
    *,
    error_floor: float = 1.0e-12,
    min_samples: int = 8,
) -> Fit:
    """Fit one log-error line against log-one-plus distance."""
    _, _, x_values, y_values = _paired_values(
        distance,
        error,
        error_floor=error_floor,
    )

    n_samples = int(x_values.size)

    if (
        n_samples < min_samples
        or np.unique(x_values).size < 2
        or np.unique(y_values).size < 2
    ):
        raise ValueError("Linear fit has insufficient nondegenerate data.")

    design = np.column_stack(
        [
            np.ones(
                n_samples,
                dtype=np.float64,
            ),
            x_values,
        ]
    )

    coefficients, sse = _least_squares(
        design,
        y_values,
    )

    return {
        "n": n_samples,
        "intercept": float(coefficients[0]),
        "slope": float(coefficients[1]),
        "sse": sse,
        "rmse_log10": float(np.sqrt(sse / n_samples)),
        "bic": _bic(
            sse,
            n_samples,
            2,
        ),
    }


def fit_continuous_segmented(
    distance: Sequence[float] | NDArray[np.floating],
    error: Sequence[float] | NDArray[np.floating],
    *,
    error_floor: float = 1.0e-12,
    min_segment_size: int = 6,
) -> Fit:
    """Fit a continuous broken line."""
    _, _, x_values, y_values = _paired_values(
        distance,
        error,
        error_floor=error_floor,
    )

    n_samples = int(x_values.size)

    candidates = _candidate_breakpoints(
        x_values,
        min_segment_size=min_segment_size,
    )

    if n_samples < 2 * min_segment_size or candidates.size == 0:
        raise ValueError("Continuous segmented fit has insufficient data.")

    best: Fit | None = None

    for breakpoint in candidates:
        hinge = np.maximum(
            0.0,
            x_values - breakpoint,
        )

        design = np.column_stack(
            [
                np.ones(
                    n_samples,
                    dtype=np.float64,
                ),
                x_values,
                hinge,
            ]
        )

        coefficients, sse = _least_squares(
            design,
            y_values,
        )

        candidate: Fit = {
            "n": n_samples,
            "breakpoint_log1p": float(breakpoint),
            "breakpoint_distance": float(np.expm1(breakpoint)),
            "intercept": float(coefficients[0]),
            "slope_before": float(coefficients[1]),
            "slope_change": float(coefficients[2]),
            "slope_after": float(coefficients[1] + coefficients[2]),
            "sse": sse,
            "rmse_log10": float(np.sqrt(sse / n_samples)),
            # Three coefficients plus one breakpoint.
            "bic": _bic(
                sse,
                n_samples,
                4,
            ),
            "n_left": int(np.sum(x_values <= breakpoint)),
            "n_right": int(np.sum(x_values > breakpoint)),
            "n_breakpoint_candidates": int(candidates.size),
        }

        if best is None or float(candidate["sse"]) < float(best["sse"]):
            best = candidate

    if best is None:
        raise RuntimeError("Continuous segmented fitting failed.")

    return best


def fit_discontinuous_threshold(
    distance: Sequence[float] | NDArray[np.floating],
    error: Sequence[float] | NDArray[np.floating],
    *,
    error_floor: float = 1.0e-12,
    min_segment_size: int = 6,
) -> Fit:
    """Fit two independent lines separated by a threshold."""
    _, _, x_values, y_values = _paired_values(
        distance,
        error,
        error_floor=error_floor,
    )

    n_samples = int(x_values.size)

    candidates = _candidate_breakpoints(
        x_values,
        min_segment_size=min_segment_size,
    )

    if n_samples < 2 * min_segment_size or candidates.size == 0:
        raise ValueError("Threshold fit has insufficient data.")

    best: Fit | None = None

    for breakpoint in candidates:
        left = x_values <= breakpoint

        right = ~left

        design = np.column_stack(
            [
                left.astype(np.float64),
                left * x_values,
                right.astype(np.float64),
                right * x_values,
            ]
        )

        coefficients, sse = _least_squares(
            design,
            y_values,
        )

        left_at_breakpoint = coefficients[0] + coefficients[1] * breakpoint

        right_at_breakpoint = coefficients[2] + coefficients[3] * breakpoint

        candidate: Fit = {
            "n": n_samples,
            "breakpoint_log1p": float(breakpoint),
            "breakpoint_distance": float(np.expm1(breakpoint)),
            "left_intercept": float(coefficients[0]),
            "slope_before": float(coefficients[1]),
            "right_intercept": float(coefficients[2]),
            "slope_after": float(coefficients[3]),
            "jump_log10_error": float(right_at_breakpoint - left_at_breakpoint),
            "sse": sse,
            "rmse_log10": float(np.sqrt(sse / n_samples)),
            # Four coefficients plus one breakpoint.
            "bic": _bic(
                sse,
                n_samples,
                5,
            ),
            "n_left": int(np.sum(left)),
            "n_right": int(np.sum(right)),
            "n_breakpoint_candidates": int(candidates.size),
        }

        if best is None or float(candidate["sse"]) < float(best["sse"]):
            best = candidate

    if best is None:
        raise RuntimeError("Threshold fitting failed.")

    return best


def predict_linear(
    fit: Fit,
    distance: Array,
) -> Array:
    x_values = np.log1p(
        np.asarray(
            distance,
            dtype=np.float64,
        )
    )

    return np.asarray(float(fit["intercept"]) + float(fit["slope"]) * x_values)


def predict_continuous(
    fit: Fit,
    distance: Array,
) -> Array:
    x_values = np.log1p(
        np.asarray(
            distance,
            dtype=np.float64,
        )
    )

    breakpoint = float(fit["breakpoint_log1p"])

    return np.asarray(
        float(fit["intercept"])
        + float(fit["slope_before"]) * x_values
        + float(fit["slope_change"])
        * np.maximum(
            0.0,
            x_values - breakpoint,
        )
    )


def predict_threshold(
    fit: Fit,
    distance: Array,
) -> Array:
    x_values = np.log1p(
        np.asarray(
            distance,
            dtype=np.float64,
        )
    )

    breakpoint = float(fit["breakpoint_log1p"])

    left = x_values <= breakpoint

    predictions = np.empty(
        x_values.shape,
        dtype=np.float64,
    )

    predictions[left] = (
        float(fit["left_intercept"]) + float(fit["slope_before"]) * x_values[left]
    )

    predictions[~left] = (
        float(fit["right_intercept"]) + float(fit["slope_after"]) * x_values[~left]
    )

    return predictions


def cross_validated_models(
    distance: Sequence[float] | NDArray[np.floating],
    error: Sequence[float] | NDArray[np.floating],
    *,
    n_splits: int = 5,
    seed: int = 0,
    error_floor: float = 1.0e-12,
    min_segment_size: int = 6,
) -> dict[str, float | int]:
    """Cross-validate all three reliability models."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least two.")

    distance_values, error_values, _, y_values = _paired_values(
        distance,
        error,
        error_floor=error_floor,
    )

    n_samples = int(distance_values.size)

    empty_result = {
        "n": n_samples,
        "n_splits": 0,
        "cv_rmse_log10_linear": float("nan"),
        "cv_rmse_log10_continuous": float("nan"),
        "cv_rmse_log10_threshold": float("nan"),
        "cv_improvement_continuous_vs_linear": float("nan"),
        "cv_improvement_threshold_vs_linear": float("nan"),
    }

    if n_samples < max(
        2 * min_segment_size + n_splits,
        2 * n_splits,
    ):
        return empty_result

    fitters: dict[
        str,
        Callable[..., Fit],
    ] = {
        "linear": fit_linear,
        "continuous": fit_continuous_segmented,
        "threshold": fit_discontinuous_threshold,
    }

    predictors = {
        "linear": predict_linear,
        "continuous": predict_continuous,
        "threshold": predict_threshold,
    }

    rng = np.random.default_rng(seed)

    folds = np.array_split(
        rng.permutation(n_samples),
        n_splits,
    )

    predictions = {
        name: np.full(
            n_samples,
            np.nan,
            dtype=np.float64,
        )
        for name in fitters
    }

    all_indices = np.arange(n_samples)

    try:
        for test_indices in folds:
            train_mask = np.ones(
                n_samples,
                dtype=bool,
            )

            train_mask[test_indices] = False

            train_indices = all_indices[train_mask]

            for name, fitter in fitters.items():
                kwargs: dict[str, Any] = {"error_floor": error_floor}

                if name == "linear":
                    kwargs["min_samples"] = 6

                else:
                    kwargs["min_segment_size"] = min_segment_size

                fit = fitter(
                    distance_values[train_indices],
                    error_values[train_indices],
                    **kwargs,
                )

                predictions[name][test_indices] = predictors[name](
                    fit,
                    distance_values[test_indices],
                )

    except ValueError:
        return empty_result

    rmse = {
        name: float(np.sqrt(np.mean((y_values - values) ** 2)))
        for name, values in predictions.items()
    }

    return {
        "n": n_samples,
        "n_splits": n_splits,
        "cv_rmse_log10_linear": rmse["linear"],
        "cv_rmse_log10_continuous": rmse["continuous"],
        "cv_rmse_log10_threshold": rmse["threshold"],
        "cv_improvement_continuous_vs_linear": (rmse["linear"] - rmse["continuous"]),
        "cv_improvement_threshold_vs_linear": (rmse["linear"] - rmse["threshold"]),
    }


def bootstrap_models(
    distance: Sequence[float] | NDArray[np.floating],
    error: Sequence[float] | NDArray[np.floating],
    *,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 0,
    error_floor: float = 1.0e-12,
    min_segment_size: int = 6,
) -> dict[str, float | int]:
    """Bootstrap both nonlinear boundary models."""
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive.")

    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between zero and one.")

    distance_values, error_values, _, _ = _paired_values(
        distance,
        error,
        error_floor=error_floor,
    )

    rng = np.random.default_rng(seed)

    continuous_values: list[tuple[float, float, float, float]] = []

    threshold_values: list[tuple[float, float, float, float]] = []

    for _ in range(n_bootstrap):
        indices = rng.integers(
            0,
            distance_values.size,
            size=distance_values.size,
        )

        try:
            fit = fit_continuous_segmented(
                distance_values[indices],
                error_values[indices],
                error_floor=error_floor,
                min_segment_size=min_segment_size,
            )

            continuous_values.append(
                (
                    float(fit["breakpoint_distance"]),
                    float(fit["slope_before"]),
                    float(fit["slope_after"]),
                    float(fit["slope_change"]),
                )
            )

        except ValueError:
            pass

        try:
            fit = fit_discontinuous_threshold(
                distance_values[indices],
                error_values[indices],
                error_floor=error_floor,
                min_segment_size=min_segment_size,
            )

            threshold_values.append(
                (
                    float(fit["breakpoint_distance"]),
                    float(fit["slope_before"]),
                    float(fit["slope_after"]),
                    float(fit["jump_log10_error"]),
                )
            )

        except ValueError:
            pass

    result: dict[
        str,
        float | int,
    ] = {
        "n_bootstrap_requested": n_bootstrap,
        "continuous_n_bootstrap_valid": len(continuous_values),
        "continuous_bootstrap_valid_fraction": (len(continuous_values) / n_bootstrap),
        "threshold_n_bootstrap_valid": len(threshold_values),
        "threshold_bootstrap_valid_fraction": (len(threshold_values) / n_bootstrap),
    }

    alpha = 0.5 * (1.0 - confidence_level)

    def add_intervals(
        values: list[tuple[float, float, float, float]],
        *,
        prefix: str,
        names: tuple[str, str, str, str],
    ) -> None:
        if not values:
            for name in names:
                result[f"{prefix}_{name}_ci_low"] = float("nan")

                result[f"{prefix}_{name}_ci_high"] = float("nan")

            return

        array = np.asarray(
            values,
            dtype=np.float64,
        )

        lower = np.quantile(
            array,
            alpha,
            axis=0,
        )

        upper = np.quantile(
            array,
            1.0 - alpha,
            axis=0,
        )

        for index, name in enumerate(names):
            result[f"{prefix}_{name}_ci_low"] = float(lower[index])

            result[f"{prefix}_{name}_ci_high"] = float(upper[index])

    add_intervals(
        continuous_values,
        prefix="continuous",
        names=(
            "breakpoint_distance",
            "slope_before",
            "slope_after",
            "slope_change",
        ),
    )

    add_intervals(
        threshold_values,
        prefix="threshold",
        names=(
            "breakpoint_distance",
            "slope_before",
            "slope_after",
            "jump_log10_error",
        ),
    )

    return result


def summarize_failure_boundaries(
    table: pd.DataFrame,
    *,
    group_columns: Sequence[str],
    distance_column: str,
    error_column: str,
    n_bootstrap: int = 0,
    confidence_level: float = 0.95,
    n_splits: int = 5,
    seed: int = 0,
    error_floor: float = 1.0e-12,
    min_segment_size: int = 6,
) -> pd.DataFrame:
    """Compare boundary models across arbitrary groups."""
    required_columns = [
        *group_columns,
        distance_column,
        error_column,
    ]

    missing = [column for column in required_columns if column not in table.columns]

    if table.empty or missing:
        raise ValueError("Failure-boundary table is empty or missing columns.")

    rows: list[dict[str, Any]] = []

    grouped = table.groupby(
        list(group_columns),
        dropna=False,
        sort=True,
    )

    for raw_key, group in grouped:
        key = (
            raw_key
            if isinstance(
                raw_key,
                tuple,
            )
            else (raw_key,)
        )

        row = dict(
            zip(
                group_columns,
                key,
                strict=True,
            )
        )

        distance_values = group[distance_column].to_numpy(dtype=np.float64)

        error_values = group[error_column].to_numpy(dtype=np.float64)

        finite = np.isfinite(distance_values) & np.isfinite(error_values)

        row.update(
            {
                "n_total": int(len(group)),
                "n_finite": int(np.sum(finite)),
                "distance_min": float(np.min(distance_values[finite])),
                "distance_median": float(np.median(distance_values[finite])),
                "distance_max": float(np.max(distance_values[finite])),
                "error_min": float(np.min(error_values[finite])),
                "error_median": float(np.median(error_values[finite])),
                "error_max": float(np.max(error_values[finite])),
            }
        )

        try:
            linear = fit_linear(
                distance_values,
                error_values,
                error_floor=error_floor,
                min_samples=(2 * min_segment_size),
            )

            continuous = fit_continuous_segmented(
                distance_values,
                error_values,
                error_floor=error_floor,
                min_segment_size=min_segment_size,
            )

            threshold = fit_discontinuous_threshold(
                distance_values,
                error_values,
                error_floor=error_floor,
                min_segment_size=min_segment_size,
            )

            cross_validation = cross_validated_models(
                distance_values,
                error_values,
                n_splits=n_splits,
                seed=_stable_seed(
                    seed,
                    (*key, "cv"),
                ),
                error_floor=error_floor,
                min_segment_size=min_segment_size,
            )

        except ValueError:
            row["fit_available"] = False
            rows.append(row)
            continue

        row["fit_available"] = True

        row.update({f"linear_{name}": value for name, value in linear.items()})

        row.update({f"continuous_{name}": value for name, value in continuous.items()})

        row.update({f"threshold_{name}": value for name, value in threshold.items()})

        row.update(cross_validation)

        if n_bootstrap > 0:
            row.update(
                bootstrap_models(
                    distance_values,
                    error_values,
                    n_bootstrap=n_bootstrap,
                    confidence_level=confidence_level,
                    seed=_stable_seed(
                        seed,
                        (*key, "bootstrap"),
                    ),
                    error_floor=error_floor,
                    min_segment_size=min_segment_size,
                )
            )

        delta_continuous = float(linear["bic"]) - float(continuous["bic"])

        delta_threshold = float(linear["bic"]) - float(threshold["bic"])

        row["delta_bic_continuous_vs_linear"] = delta_continuous

        row["delta_bic_threshold_vs_linear"] = delta_threshold

        bic_values = {
            "linear": float(linear["bic"]),
            "continuous": float(continuous["bic"]),
            "threshold": float(threshold["bic"]),
        }

        row["preferred_model_bic"] = min(
            bic_values,
            key=bic_values.get,
        )

        cv_values = {
            "linear": float(cross_validation["cv_rmse_log10_linear"]),
            "continuous": float(cross_validation["cv_rmse_log10_continuous"]),
            "threshold": float(cross_validation["cv_rmse_log10_threshold"]),
        }

        finite_cv = {
            name: value for name, value in cv_values.items() if np.isfinite(value)
        }

        row["preferred_model_cv"] = (
            min(
                finite_cv,
                key=finite_cv.get,
            )
            if finite_cv
            else "unavailable"
        )

        row["continuous_slope_steepens"] = float(continuous["slope_change"]) > 0.0

        row["threshold_positive_jump"] = float(threshold["jump_log10_error"]) > 0.0

        row["continuous_evidence_score"] = (
            int(delta_continuous >= 2.0)
            + int(float(cross_validation["cv_improvement_continuous_vs_linear"]) > 0.0)
            + int(row["continuous_slope_steepens"])
        )

        row["threshold_evidence_score"] = (
            int(delta_threshold >= 2.0)
            + int(float(cross_validation["cv_improvement_threshold_vs_linear"]) > 0.0)
            + int(row["threshold_positive_jump"])
        )

        rows.append(row)

    return pd.DataFrame(rows)
