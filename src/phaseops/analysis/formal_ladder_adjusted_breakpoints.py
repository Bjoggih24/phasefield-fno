"""Shell-adjusted breakpoint analysis for the formal Allen--Cahn ladder."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

Array = NDArray[np.float64]

ModelName = Literal[
    "linear",
    "continuous",
    "threshold",
]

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

TARGET_COLUMNS: dict[str, str] = {
    "final_error": ("model_relative_l2_final_seed_mean"),
    "time_mean_error": ("model_relative_l2_mean_seed_mean"),
    "max_over_time_error": ("model_relative_l2_max_seed_mean"),
}

DISTANCE_COLUMN = "support_distance_knn_mean"


@dataclass(frozen=True)
class AdjustedFit:
    """One fitted shell-adjusted reliability model."""

    model_name: ModelName
    coefficients: Array
    coefficient_names: tuple[str, ...]
    breakpoint_log1p: float | None
    n: int
    n_parameters: int
    sse: float
    n_left: int | None = None
    n_right: int | None = None
    n_breakpoint_candidates: int = 0

    @property
    def rmse_log10(self) -> float:
        return float(np.sqrt(self.sse / self.n))

    @property
    def bic(self) -> float:
        safe_sse = max(
            self.sse,
            np.finfo(np.float64).tiny,
        )

        return float(
            self.n * np.log(safe_sse / self.n) + self.n_parameters * np.log(self.n)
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


def _require_columns(
    table: pd.DataFrame,
    columns: Sequence[str],
) -> None:
    if table.empty:
        raise ValueError("Input table must be non-empty.")

    missing = [column for column in columns if column not in table.columns]

    if missing:
        raise ValueError("Input table is missing columns: " + ", ".join(missing))


def _validate_shells(
    table: pd.DataFrame,
) -> None:
    observed = set(table["shell"].astype(str).unique())

    expected = set(SHELLS)

    if observed != expected:
        raise ValueError(
            "Unexpected shell set: "
            f"observed={sorted(observed)}, "
            f"expected={sorted(expected)}."
        )


def _prepare_values(
    table: pd.DataFrame,
    *,
    target_column: str,
    error_floor: float,
) -> tuple[Array, Array]:
    if error_floor <= 0.0:
        raise ValueError("error_floor must be positive.")

    _require_columns(
        table,
        (
            "shell",
            DISTANCE_COLUMN,
            target_column,
        ),
    )

    _validate_shells(table)

    distance = table[DISTANCE_COLUMN].to_numpy(dtype=np.float64)

    error = table[target_column].to_numpy(dtype=np.float64)

    if not (np.isfinite(distance).all() and np.isfinite(error).all()):
        raise ValueError("Distance and error must be finite.")

    if np.any(distance < 0.0) or np.any(error < 0.0):
        raise ValueError("Distance and error must be nonnegative.")

    transformed_distance = np.log1p(distance)

    transformed_error = np.log10(
        np.maximum(
            error,
            error_floor,
        )
    )

    return (
        transformed_distance,
        transformed_error,
    )


def _shell_intercept_design(
    table: pd.DataFrame,
) -> tuple[
    Array,
    tuple[str, ...],
]:
    shell_values = table["shell"].astype(str)

    columns = [
        np.ones(
            len(table),
            dtype=np.float64,
        )
    ]

    names = ["intercept"]

    for shell in SHELLS[1:]:
        columns.append(shell_values.eq(shell).to_numpy(dtype=np.float64))

        names.append(f"shell_{shell}_offset")

    return (
        np.column_stack(columns),
        tuple(names),
    )


def _design_matrix(
    table: pd.DataFrame,
    *,
    transformed_distance: Array,
    model_name: ModelName,
    breakpoint_log1p: float | None,
) -> tuple[
    Array,
    tuple[str, ...],
]:
    shell_design, shell_names = _shell_intercept_design(table)

    columns = [
        shell_design,
        transformed_distance[:, None],
    ]

    names = [
        *shell_names,
        "log1p_distance",
    ]

    if model_name == "continuous":
        if breakpoint_log1p is None:
            raise ValueError("Continuous model requires a breakpoint.")

        hinge = np.maximum(
            0.0,
            transformed_distance - breakpoint_log1p,
        )

        columns.append(hinge[:, None])

        names.append("distance_hinge")

    elif model_name == "threshold":
        if breakpoint_log1p is None:
            raise ValueError("Threshold model requires a breakpoint.")

        right_indicator = (transformed_distance > breakpoint_log1p).astype(np.float64)

        hinge = np.maximum(
            0.0,
            transformed_distance - breakpoint_log1p,
        )

        columns.extend(
            [
                right_indicator[:, None],
                hinge[:, None],
            ]
        )

        names.extend(
            [
                "threshold_jump",
                "distance_hinge",
            ]
        )

    elif model_name != "linear":
        raise ValueError(f"Unknown model name: {model_name}")

    return (
        np.column_stack(columns),
        tuple(names),
    )


def _candidate_breakpoints(
    transformed_distance: Array,
    *,
    min_segment_size: int,
    max_candidates: int | None = None,
) -> Array:
    if min_segment_size < 2:
        raise ValueError("min_segment_size must be at least two.")

    if max_candidates is not None and max_candidates <= 0:
        raise ValueError("max_candidates must be positive.")

    unique_values = np.unique(transformed_distance)

    if unique_values.size < 3:
        return np.empty(
            0,
            dtype=np.float64,
        )

    candidate_values = 0.5 * (unique_values[:-1] + unique_values[1:])

    candidate_values = np.asarray(
        [
            breakpoint
            for breakpoint in candidate_values
            if (
                np.count_nonzero(transformed_distance <= breakpoint) >= min_segment_size
                and np.count_nonzero(transformed_distance > breakpoint)
                >= min_segment_size
            )
        ],
        dtype=np.float64,
    )

    if max_candidates is not None and candidate_values.size > max_candidates:
        candidate_indices = np.rint(
            np.linspace(
                0,
                candidate_values.size - 1,
                num=max_candidates,
            )
        ).astype(np.int64)

        candidate_values = candidate_values[np.unique(candidate_indices)]

    return candidate_values


def _least_squares(
    design: Array,
    target: Array,
) -> tuple[
    Array,
    float,
]:
    coefficients, *_ = np.linalg.lstsq(
        design,
        target,
        rcond=None,
    )

    residual = target - design @ coefficients

    return (
        coefficients.astype(np.float64),
        float(np.sum(residual**2)),
    )


def fit_shell_adjusted_model(
    table: pd.DataFrame,
    *,
    target_column: str,
    model_name: ModelName,
    error_floor: float = 1.0e-12,
    min_segment_size: int = 64,
    max_breakpoint_candidates: int | None = None,
) -> AdjustedFit:
    """Fit one shell-adjusted reliability model."""
    transformed_distance, transformed_error = _prepare_values(
        table,
        target_column=target_column,
        error_floor=error_floor,
    )

    n = len(table)

    if model_name == "linear":
        design, names = _design_matrix(
            table,
            transformed_distance=(transformed_distance),
            model_name="linear",
            breakpoint_log1p=None,
        )

        coefficients, sse = _least_squares(
            design,
            transformed_error,
        )

        return AdjustedFit(
            model_name="linear",
            coefficients=coefficients,
            coefficient_names=names,
            breakpoint_log1p=None,
            n=n,
            n_parameters=design.shape[1],
            sse=sse,
        )

    candidates = _candidate_breakpoints(
        transformed_distance,
        min_segment_size=min_segment_size,
        max_candidates=max_breakpoint_candidates,
    )

    if candidates.size == 0:
        raise ValueError("No valid breakpoint candidates.")

    best_fit: AdjustedFit | None = None

    for breakpoint in candidates:
        design, names = _design_matrix(
            table,
            transformed_distance=(transformed_distance),
            model_name=model_name,
            breakpoint_log1p=float(breakpoint),
        )

        coefficients, sse = _least_squares(
            design,
            transformed_error,
        )

        # Count the searched breakpoint itself as a parameter.
        n_parameters = design.shape[1] + 1

        candidate = AdjustedFit(
            model_name=model_name,
            coefficients=coefficients,
            coefficient_names=names,
            breakpoint_log1p=float(breakpoint),
            n=n,
            n_parameters=n_parameters,
            sse=sse,
            n_left=int(np.count_nonzero(transformed_distance <= breakpoint)),
            n_right=int(np.count_nonzero(transformed_distance > breakpoint)),
            n_breakpoint_candidates=int(candidates.size),
        )

        if best_fit is None or candidate.sse < best_fit.sse:
            best_fit = candidate

    if best_fit is None:
        raise RuntimeError("Breakpoint fitting failed.")

    return best_fit


def predict_shell_adjusted_model(
    fit: AdjustedFit,
    table: pd.DataFrame,
) -> Array:
    """Predict log10 error from a shell-adjusted fit."""
    distance = table[DISTANCE_COLUMN].to_numpy(dtype=np.float64)

    transformed_distance = np.log1p(distance)

    design, names = _design_matrix(
        table,
        transformed_distance=(transformed_distance),
        model_name=fit.model_name,
        breakpoint_log1p=(fit.breakpoint_log1p),
    )

    if names != fit.coefficient_names:
        raise RuntimeError("Prediction design differs from fit design.")

    return np.asarray(
        design @ fit.coefficients,
        dtype=np.float64,
    )


def _fit_record(
    fit: AdjustedFit,
    table: pd.DataFrame,
) -> dict[str, float | int]:
    record: dict[
        str,
        float | int,
    ] = {
        "n": fit.n,
        "n_parameters": (fit.n_parameters),
        "sse": fit.sse,
        "rmse_log10": (fit.rmse_log10),
        "bic": fit.bic,
    }

    coefficient_map = dict(
        zip(
            fit.coefficient_names,
            fit.coefficients,
            strict=True,
        )
    )

    for name, value in coefficient_map.items():
        record[name] = float(value)

    if fit.breakpoint_log1p is not None:
        record["breakpoint_log1p"] = fit.breakpoint_log1p

        record["breakpoint_distance"] = float(np.expm1(fit.breakpoint_log1p))

        record["n_left"] = int(fit.n_left if fit.n_left is not None else 0)

        record["n_right"] = int(fit.n_right if fit.n_right is not None else 0)

        record["n_breakpoint_candidates"] = fit.n_breakpoint_candidates

        distance_log = np.log1p(table[DISTANCE_COLUMN].to_numpy(dtype=np.float64))

        for shell in SHELLS:
            shell_mask = table["shell"].astype(str).eq(shell).to_numpy()

            record[f"n_left_{shell}"] = int(
                np.count_nonzero(shell_mask & (distance_log <= fit.breakpoint_log1p))
            )

            record[f"n_right_{shell}"] = int(
                np.count_nonzero(shell_mask & (distance_log > fit.breakpoint_log1p))
            )

    if fit.model_name == "linear":
        record["slope"] = float(coefficient_map["log1p_distance"])

    elif fit.model_name == "continuous":
        slope_before = float(coefficient_map["log1p_distance"])

        slope_change = float(coefficient_map["distance_hinge"])

        record["slope_before"] = slope_before

        record["slope_change"] = slope_change

        record["slope_after"] = slope_before + slope_change

    elif fit.model_name == "threshold":
        slope_before = float(coefficient_map["log1p_distance"])

        slope_change = float(coefficient_map["distance_hinge"])

        record["slope_before"] = slope_before

        record["slope_change"] = slope_change

        record["slope_after"] = slope_before + slope_change

        record["jump_log10_error"] = float(coefficient_map["threshold_jump"])

    return record


def _add_stratified_folds(
    table: pd.DataFrame,
    *,
    n_splits: int,
    seed: int,
) -> pd.DataFrame:
    if n_splits < 2:
        raise ValueError("n_splits must be at least two.")

    result = table.reset_index(drop=True).copy()

    result["cv_fold"] = -1

    for shell in SHELLS:
        shell_indices = result.index[result["shell"].astype(str).eq(shell)].to_numpy(
            dtype=np.int64
        )

        if shell_indices.size < n_splits:
            raise ValueError(
                f"Shell {shell} has too few rows " "for the requested folds."
            )

        rng = np.random.default_rng(
            _stable_seed(
                seed,
                (shell,),
            )
        )

        shuffled = rng.permutation(shell_indices)

        for fold, fold_indices in enumerate(
            np.array_split(
                shuffled,
                n_splits,
            )
        ):
            result.loc[
                fold_indices,
                "cv_fold",
            ] = fold

    if (result["cv_fold"] < 0).any():
        raise ValueError("Some trajectories did not receive a fold.")

    result["cv_fold"] = result["cv_fold"].astype(int)

    return result


def cross_validate_shell_adjusted_models(
    table: pd.DataFrame,
    *,
    target_column: str,
    n_splits: int = 5,
    seed: int = 0,
    error_floor: float = 1.0e-12,
    min_segment_size: int = 64,
) -> dict[str, float | int]:
    """Cross-validate all three shell-adjusted models."""
    folded = _add_stratified_folds(
        table,
        n_splits=n_splits,
        seed=seed,
    )

    target = np.log10(
        np.maximum(
            folded[target_column].to_numpy(dtype=np.float64),
            error_floor,
        )
    )

    model_names: tuple[
        ModelName,
        ...,
    ] = (
        "linear",
        "continuous",
        "threshold",
    )

    predictions = {
        model_name: np.full(
            len(folded),
            np.nan,
            dtype=np.float64,
        )
        for model_name in model_names
    }

    for fold in range(n_splits):
        test_mask = folded["cv_fold"].to_numpy() == fold

        train_table = folded.loc[~test_mask]

        test_table = folded.loc[test_mask]

        for model_name in model_names:
            fit = fit_shell_adjusted_model(
                train_table,
                target_column=target_column,
                model_name=model_name,
                error_floor=error_floor,
                min_segment_size=(min_segment_size),
            )

            predictions[model_name][test_mask] = predict_shell_adjusted_model(
                fit,
                test_table,
            )

    rmse = {
        model_name: float(np.sqrt(np.mean((target - model_predictions) ** 2)))
        for (
            model_name,
            model_predictions,
        ) in predictions.items()
    }

    return {
        "n": int(len(folded)),
        "n_splits": n_splits,
        "cv_rmse_log10_linear": (rmse["linear"]),
        "cv_rmse_log10_continuous": (rmse["continuous"]),
        "cv_rmse_log10_threshold": (rmse["threshold"]),
        "cv_improvement_continuous_vs_linear": (rmse["linear"] - rmse["continuous"]),
        "cv_improvement_threshold_vs_linear": (rmse["linear"] - rmse["threshold"]),
    }


def summarize_shell_adjusted_breakpoints(
    table: pd.DataFrame,
    *,
    target_columns: Mapping[
        str,
        str,
    ] = TARGET_COLUMNS,
    support_levels: Sequence[str] = (SUPPORT_LEVELS),
    n_splits: int = 5,
    seed: int = 20260721,
    error_floor: float = 1.0e-12,
    min_segment_size: int = 64,
) -> pd.DataFrame:
    """Compare shell-adjusted curve shapes for each support."""
    required_columns = {
        "support_level",
        "shell",
        DISTANCE_COLUMN,
        *target_columns.values(),
    }

    missing = sorted(required_columns - set(table.columns))

    if missing:
        raise ValueError(
            "Formal-ladder table is missing columns: " + ", ".join(missing)
        )

    observed_supports = set(table["support_level"].astype(str).unique())

    expected_supports = set(support_levels)

    if observed_supports != expected_supports:
        raise ValueError(
            "Unexpected support levels: "
            f"observed={sorted(observed_supports)}, "
            f"expected={sorted(expected_supports)}."
        )

    rows: list[dict[str, Any]] = []

    for target_index, (
        target_name,
        target_column,
    ) in enumerate(target_columns.items()):
        for support_index, support_level in enumerate(support_levels):
            group = table.loc[
                table["support_level"].astype(str) == support_level
            ].reset_index(drop=True)

            _validate_shells(group)

            linear = fit_shell_adjusted_model(
                group,
                target_column=target_column,
                model_name="linear",
                error_floor=error_floor,
                min_segment_size=(min_segment_size),
            )

            continuous = fit_shell_adjusted_model(
                group,
                target_column=(target_column),
                model_name="continuous",
                error_floor=error_floor,
                min_segment_size=(min_segment_size),
            )

            threshold = fit_shell_adjusted_model(
                group,
                target_column=(target_column),
                model_name="threshold",
                error_floor=error_floor,
                min_segment_size=(min_segment_size),
            )

            cross_validation = cross_validate_shell_adjusted_models(
                group,
                target_column=(target_column),
                n_splits=n_splits,
                seed=_stable_seed(
                    seed,
                    (
                        support_level,
                        target_name,
                        target_index,
                        support_index,
                    ),
                ),
                error_floor=error_floor,
                min_segment_size=(min_segment_size),
            )

            row: dict[str, Any] = {
                "support_level": support_level,
                "target": target_name,
                "target_column": target_column,
                "n": int(len(group)),
            }

            for model_name, fit in (
                (
                    "linear",
                    linear,
                ),
                (
                    "continuous",
                    continuous,
                ),
                (
                    "threshold",
                    threshold,
                ),
            ):
                record = _fit_record(
                    fit,
                    group,
                )

                row.update(
                    {f"{model_name}_{key}": value for key, value in record.items()}
                )

            row.update(cross_validation)

            row["delta_bic_continuous_vs_linear"] = linear.bic - continuous.bic

            row["delta_bic_threshold_vs_linear"] = linear.bic - threshold.bic

            bic_values = {
                "linear": linear.bic,
                "continuous": (continuous.bic),
                "threshold": (threshold.bic),
            }

            row["preferred_model_bic"] = min(
                bic_values,
                key=bic_values.get,
            )

            cv_values = {
                "linear": row["cv_rmse_log10_linear"],
                "continuous": row["cv_rmse_log10_continuous"],
                "threshold": row["cv_rmse_log10_threshold"],
            }

            row["preferred_model_cv"] = min(
                cv_values,
                key=cv_values.get,
            )

            supported = (
                row["cv_improvement_continuous_vs_linear"] > 0.0
                and row["delta_bic_continuous_vs_linear"] >= 2.0
            )

            row["continuous_supported_by_cv_and_bic"] = supported

            row["primary_curve_shape"] = (
                "continuous_segmented" if supported else "linear"
            )

            rows.append(row)

    result = pd.DataFrame(rows)

    support_order = {support: index for index, support in enumerate(support_levels)}

    target_order = {target: index for index, target in enumerate(target_columns)}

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
