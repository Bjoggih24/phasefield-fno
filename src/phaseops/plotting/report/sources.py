"""Canonical source paths and strict report-data loaders."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from phaseops.plotting.report.labels import (
    AC_SUPPORT_METHODS,
    CH_METHODS,
    EVALUATIONS,
    SHELLS,
    SUPPORT_LEVELS,
    ordered,
)
from phaseops.plotting.report.types import (
    F1Inputs,
    ReliabilityInputs,
    RolloutBundle,
    SeedComparison,
    SupportMatrices,
)


@dataclass(frozen=True)
class ReportPaths:
    """All canonical report sources relative to a repository root."""

    root: Path

    @classmethod
    def discover(cls, start: str | Path | None = None) -> ReportPaths:
        """Find the checkout root using ``pyproject.toml``."""
        current = Path(start or Path.cwd()).resolve()
        for candidate in (current, *current.parents):
            if (candidate / "pyproject.toml").is_file():
                return cls(candidate)
        raise FileNotFoundError("Could not locate repository root.")

    @property
    def ac_support_dir(self) -> Path:
        return self.root / (
            "results/ablations/allen_cahn/training_support/"
            "support_sweep_original512_same1024_wide512"
        )

    @property
    def ch_structure_dir(self) -> Path:
        return self.root / (
            "results/ablations/cahn_hilliard/structure_preservation/"
            "mean_free_residual/mean_free_vs_projection_and_penalty"
        )

    @property
    def support_ladder_dir(self) -> Path:
        return self.root / "results/support_geometry/allen_cahn/support_ladder"

    @property
    def report_exports(self) -> Path:
        return self.root / (
            "artifacts/rollouts/report_exports/allen_cahn/" "ood_initial_conditions"
        )

    @property
    def report_figures(self) -> Path:
        return self.root / "results/figures/report"

    @property
    def report_tables(self) -> Path:
        return self.root / "results/tables/report"


def require_columns(table: pd.DataFrame, columns: Collection[str]) -> None:
    """Require named columns with deterministic diagnostics."""
    missing = sorted(column for column in columns if column not in table.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))


def select_unique(
    table: pd.DataFrame,
    selectors: dict[str, Any],
    *,
    source: str,
) -> pd.Series:
    """Select exactly one row or fail with a useful diagnostic."""
    selected = table
    for column, value in selectors.items():
        require_columns(selected, [column])
        selected = selected.loc[selected[column] == value]
    if len(selected) != 1:
        raise ValueError(
            f"Expected one row in {source} for {selectors!r}; found {len(selected)}."
        )
    return selected.iloc[0]


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing canonical report source: {path}")
    return pd.read_csv(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_finite(table: pd.DataFrame, columns: Collection[str]) -> None:
    require_columns(table, columns)
    values = table[list(columns)].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Non-finite values in columns {sorted(columns)!r}.")


def _validate_seed_groups(
    table: pd.DataFrame,
    *,
    methods: tuple[str, ...],
    evaluations: tuple[str, ...] = EVALUATIONS,
) -> None:
    ordered(set(table["method"].astype(str)), methods, name="methods")
    ordered(set(table["eval_dataset"].astype(str)), evaluations, name="evaluations")
    counts = table.groupby(["method", "eval_dataset"], sort=True)["seed"].nunique()
    if not (counts == 3).all():
        raise ValueError(
            "Every method/evaluation cell must contain exactly three seeds."
        )
    duplicates = table.duplicated(["method", "eval_dataset", "seed"])
    if duplicates.any():
        raise ValueError("Duplicate method/evaluation/seed rows found.")


def _validate_stored_seed_summary(
    by_seed: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    metric: str,
) -> None:
    """Cross-check stored arithmetic means and sample SDs."""
    keys = ["method", "eval_dataset"]
    if summary.duplicated(keys).any():
        raise ValueError("Duplicate method/evaluation summary rows found.")
    grouped = (
        by_seed.groupby(keys, sort=True)[metric].agg(["mean", "std"]).reset_index()
    )
    merged = summary.merge(grouped, on=keys, how="outer", validate="one_to_one")
    if len(merged) != len(summary):
        raise ValueError("Point and summary tables have inconsistent cells.")
    mean_column = f"{metric}_mean"
    std_column = f"{metric}_std"
    require_columns(merged, [mean_column, std_column])
    if not np.allclose(merged[mean_column], merged["mean"], rtol=1.0e-12):
        raise ValueError(f"Stored {metric} means disagree with seed rows.")
    if not np.allclose(merged[std_column], merged["std"], rtol=1.0e-12):
        raise ValueError(f"Stored {metric} SDs disagree with seed rows.")


def load_f2_inputs(paths: ReportPaths) -> SeedComparison:
    """Load the frozen Allen--Cahn training-support comparison."""
    by_seed_path = paths.ac_support_dir / "comparison_by_seed.csv"
    summary_path = paths.ac_support_dir / "comparison_mean_std.csv"
    by_seed = _read_csv(by_seed_path)
    summary = _read_csv(summary_path)
    by_seed = by_seed.loc[by_seed["method"].isin(AC_SUPPORT_METHODS)].copy()
    summary = summary.loc[summary["method"].isin(AC_SUPPORT_METHODS)].copy()
    required = ["method", "seed", "eval_dataset", "model_final_relL2"]
    require_columns(by_seed, required)
    _require_finite(by_seed, ["seed", "model_final_relL2"])
    _validate_seed_groups(by_seed, methods=AC_SUPPORT_METHODS)
    expected = len(AC_SUPPORT_METHODS) * len(EVALUATIONS)
    if len(summary) != expected:
        raise ValueError(f"Expected {expected} F2 summary rows; found {len(summary)}.")
    _require_finite(
        summary,
        ["model_final_relL2_mean", "model_final_relL2_std"],
    )
    _validate_stored_seed_summary(
        by_seed,
        summary,
        metric="model_final_relL2",
    )
    return SeedComparison(by_seed, summary, (by_seed_path, summary_path))


def load_f3_inputs(paths: ReportPaths) -> SupportMatrices:
    """Load and validate the three frozen 4-by-5 support matrices."""
    rollouts = paths.support_ladder_dir / "rollouts"
    matrix_files = (
        rollouts / "final_error_mean_matrix.csv",
        rollouts / "time_mean_error_matrix.csv",
        rollouts / "max_over_time_error_matrix.csv",
    )
    summary_path = rollouts / "summary_by_support_shell.csv"
    raw_matrices = [_read_csv(path).set_index("support_level") for path in matrix_files]
    matrices: list[pd.DataFrame] = []
    for matrix in raw_matrices:
        ordered(set(matrix.index.astype(str)), SUPPORT_LEVELS, name="support levels")
        ordered(set(matrix.columns.astype(str)), SHELLS, name="shells")
        matrix = matrix.loc[list(SUPPORT_LEVELS), list(SHELLS)]
        if matrix.shape != (4, 5):
            raise ValueError(f"Expected a 4x5 support matrix; found {matrix.shape}.")
        if not np.all(np.isfinite(matrix.to_numpy(dtype=np.float64))):
            raise ValueError("Support matrices must contain only finite values.")
        if np.any(matrix.to_numpy(dtype=np.float64) <= 0.0):
            raise ValueError("Support matrices must be strictly positive.")
        matrices.append(matrix)
    final, time_mean, maximum = matrices
    summary = _read_csv(summary_path)
    require_columns(
        summary,
        [
            "support_level",
            "shell",
            "final_error_mean",
            "time_mean_error_mean",
            "max_over_time_error_mean",
        ],
    )
    if summary.duplicated(["support_level", "shell"]).any() or len(summary) != 20:
        raise ValueError("Support-shell summary must have exactly 20 unique cells.")
    for column, matrix in (
        ("final_error_mean", final),
        ("time_mean_error_mean", time_mean),
        ("max_over_time_error_mean", maximum),
    ):
        pivot = summary.pivot(
            index="support_level",
            columns="shell",
            values=column,
        ).loc[list(SUPPORT_LEVELS), list(SHELLS)]
        if not np.allclose(pivot.to_numpy(), matrix.to_numpy(), rtol=1.0e-12):
            raise ValueError(f"{column} matrix disagrees with support-shell summary.")
    return SupportMatrices(
        final,
        time_mean,
        maximum,
        (*matrix_files, summary_path),
    )


def matrix_argmins(inputs: SupportMatrices) -> dict[str, dict[str, str]]:
    """Return the best support level in each shell for every target."""
    result: dict[str, dict[str, str]] = {}
    for target, matrix in (
        ("final_error", inputs.final),
        ("time_mean_error", inputs.time_mean),
        ("max_over_time_error", inputs.maximum),
    ):
        result[target] = {shell: str(matrix[shell].idxmin()) for shell in SHELLS}
    return result


def load_f4_inputs(paths: ReportPaths) -> ReliabilityInputs:
    """Load frozen trajectory data and the shell-adjusted evidence synthesis."""
    trajectory_path = (
        paths.support_ladder_dir / "rollouts/support_ladder_rollouts_by_trajectory.csv"
    )
    synthesis_path = (
        paths.support_ladder_dir / "synthesis/breakpoint_evidence_synthesis.csv"
    )
    trajectories = _read_csv(trajectory_path)
    synthesis = _read_csv(synthesis_path)
    required = [
        "support_level",
        "shell",
        "support_distance_knn_mean",
        "model_relative_l2_final_seed_mean",
    ]
    require_columns(trajectories, required)
    _require_finite(
        trajectories,
        ["support_distance_knn_mean", "model_relative_l2_final_seed_mean"],
    )
    ordered(
        set(trajectories["support_level"].astype(str)),
        SUPPORT_LEVELS,
        name="support levels",
    )
    ordered(set(trajectories["shell"].astype(str)), SHELLS, name="shells")
    if len(trajectories) != 4 * 5 * 128:
        raise ValueError("F4 requires 128 trajectories in every support/shell cell.")
    if trajectories.duplicated(["support_level", "shell", "trajectory_index"]).any():
        raise ValueError("Duplicate F4 support/shell/trajectory rows found.")
    counts = trajectories.groupby(["support_level", "shell"], sort=True).size()
    if len(counts) != 20 or not (counts == 128).all():
        raise ValueError("F4 requires 128 trajectories in each support/shell cell.")
    require_columns(
        synthesis,
        [
            "support_level",
            "target",
            "continuous_intercept",
            "continuous_log1p_distance",
            "continuous_distance_hinge",
            "continuous_breakpoint_distance",
            "breakpoint_distance_ci_low",
            "breakpoint_distance_ci_high",
            "linear_intercept",
            "linear_log1p_distance",
            "linear_shell_a1_offset",
            "linear_shell_a2_offset",
            "linear_shell_a3_offset",
            "linear_shell_a4_offset",
            "primary_curve_shape",
            "breakpoint_evidence_class",
            "breakpoint_reportable",
        ],
    )
    final = synthesis.loc[synthesis["target"] == "final_error"]
    if set(final["support_level"]) != set(SUPPORT_LEVELS) or len(final) != 4:
        raise ValueError("F4 synthesis must have one final-error row per support.")
    reportable = {
        str(row.support_level): bool(row.breakpoint_reportable)
        for row in final.itertuples()
    }
    if reportable != {"s0": True, "s1": True, "s2": False, "s3": False}:
        raise ValueError(f"Unexpected frozen F4 reportability: {reportable!r}.")
    s3 = select_unique(
        final,
        {"support_level": "s3"},
        source="F4 final-error synthesis",
    )
    if str(s3["primary_curve_shape"]) != "linear":
        raise ValueError("Frozen S3 final-error primary curve must be linear.")
    if bool(s3["breakpoint_reportable"]):
        raise ValueError("Frozen S3 final-error breakpoint must be non-reportable.")
    linear_columns = [
        "linear_intercept",
        "linear_log1p_distance",
        "linear_shell_a1_offset",
        "linear_shell_a2_offset",
        "linear_shell_a3_offset",
        "linear_shell_a4_offset",
    ]
    if not np.all(np.isfinite(s3[linear_columns].to_numpy(dtype=np.float64))):
        raise ValueError("Frozen S3 final-error linear coefficients must be finite.")
    return ReliabilityInputs(
        trajectories, final.copy(), (trajectory_path, synthesis_path)
    )


def evaluate_shell_adjusted_continuous(
    fit: pd.Series,
    distance: np.ndarray,
    shell: str,
) -> np.ndarray:
    """Evaluate a stored shell-adjusted continuous segmented relation."""
    if shell not in SHELLS:
        raise ValueError(f"Unknown shell: {shell!r}.")
    x = np.log1p(np.asarray(distance, dtype=np.float64))
    breakpoint = float(fit["continuous_breakpoint_log1p"])
    value = (
        float(fit["continuous_intercept"])
        + float(fit["continuous_log1p_distance"]) * x
        + float(fit["continuous_distance_hinge"]) * np.maximum(x - breakpoint, 0.0)
    )
    if shell != "a0":
        value = value + float(fit[f"continuous_shell_{shell}_offset"])
    return np.power(10.0, value)


def evaluate_shell_adjusted_linear(
    fit: pd.Series,
    distance: np.ndarray,
    shell: str,
) -> np.ndarray:
    """Evaluate a stored shell-adjusted linear relation without refitting."""
    if shell not in SHELLS:
        raise ValueError(f"Unknown shell: {shell!r}.")
    x = np.log1p(np.asarray(distance, dtype=np.float64))
    value = float(fit["linear_intercept"]) + float(fit["linear_log1p_distance"]) * x
    if shell != "a0":
        value = value + float(fit[f"linear_shell_{shell}_offset"])
    return np.power(10.0, value)


def load_f5_inputs(paths: ReportPaths) -> SeedComparison:
    """Load the frozen Cahn--Hilliard structural comparison."""
    by_seed_path = paths.ch_structure_dir / "comparison_by_seed.csv"
    summary_path = paths.ch_structure_dir / "comparison_mean_std.csv"
    by_seed = _read_csv(by_seed_path)
    summary = _read_csv(summary_path)
    by_seed = by_seed.loc[by_seed["method"].isin(CH_METHODS)].copy()
    summary = summary.loc[summary["method"].isin(CH_METHODS)].copy()
    require_columns(
        by_seed,
        [
            "method",
            "seed",
            "eval_dataset",
            "model_final_relL2",
            "pred_mass_drift_mean",
        ],
    )
    _require_finite(
        by_seed,
        ["seed", "model_final_relL2", "pred_mass_drift_mean"],
    )
    _validate_seed_groups(by_seed, methods=CH_METHODS)
    if np.any(by_seed["pred_mass_drift_mean"].to_numpy(dtype=float) < 0.0):
        raise ValueError("Mass-drift values must be non-negative.")
    expected = len(CH_METHODS) * len(EVALUATIONS)
    if len(summary) != expected:
        raise ValueError(f"Expected {expected} F5 summary rows; found {len(summary)}.")
    _validate_stored_seed_summary(
        by_seed,
        summary,
        metric="model_final_relL2",
    )
    _validate_stored_seed_summary(
        by_seed,
        summary,
        metric="pred_mass_drift_mean",
    )
    return SeedComparison(by_seed, summary, (by_seed_path, summary_path))


def load_rollout_bundle(paths: ReportPaths, trajectory_index: int) -> RolloutBundle:
    """Load one validated report-only trajectory bundle."""
    if trajectory_index not in {0, 1}:
        raise ValueError("Only approved trajectory indices 0 and 1 are report exports.")
    stem = f"trajectory_{trajectory_index:03d}"
    npz_path = paths.report_exports / f"{stem}.npz"
    json_path = paths.report_exports / f"{stem}.json"
    if not npz_path.is_file() or not json_path.is_file():
        raise FileNotFoundError(
            f"Missing F1 report export for trajectory {trajectory_index}; "
            "run scripts/export_report_rollout_arrays.py explicitly."
        )
    metadata = json.loads(json_path.read_text(encoding="utf-8"))
    with np.load(npz_path, allow_pickle=False) as data:
        arrays = {name: data[name].copy() for name in data.files}
    required = {
        "reference",
        "prediction",
        "signed_error",
        "absolute_error",
        "relative_l2",
        "mse",
        "reference_energy",
        "prediction_energy",
        "reference_mass",
        "prediction_mass",
        "x",
        "t",
        "epsilon",
        "mobility",
        "trajectory_index",
    }
    missing = sorted(required - arrays.keys())
    if missing:
        raise ValueError(f"Report rollout bundle is missing arrays: {missing!r}.")
    if arrays["reference"].shape != arrays["prediction"].shape:
        raise ValueError("Reference and prediction arrays must have matching shapes.")
    if not all(np.all(np.isfinite(value)) for value in arrays.values()):
        raise ValueError("Report rollout bundle contains non-finite values.")
    reference_shape = arrays["reference"].shape
    if len(reference_shape) != 2:
        raise ValueError("Reference and prediction arrays must be time-by-space.")
    n_time, n_space = reference_shape
    if arrays["t"].shape != (n_time,) or arrays["x"].shape != (n_space,):
        raise ValueError("Rollout time/grid coordinates do not align with fields.")
    for name in (
        "relative_l2",
        "mse",
        "reference_energy",
        "prediction_energy",
        "reference_mass",
        "prediction_mass",
    ):
        if arrays[name].shape != (n_time,):
            raise ValueError(f"Rollout diagnostic {name!r} is not time-aligned.")
    if not np.allclose(
        arrays["signed_error"],
        arrays["prediction"] - arrays["reference"],
        rtol=0.0,
        atol=0.0,
    ):
        raise ValueError("Stored signed error disagrees with prediction-reference.")
    if not np.allclose(
        arrays["absolute_error"],
        np.abs(arrays["signed_error"]),
        rtol=0.0,
        atol=0.0,
    ):
        raise ValueError("Stored absolute error disagrees with signed error.")
    identity = (
        int(metadata.get("checkpoint_epoch", -1)),
        int(metadata.get("seed", -1)),
        metadata.get("prediction_mode"),
        int(metadata.get("trajectory_index", -1)),
        int(arrays["trajectory_index"]),
    )
    expected_identity = (172, 5101, "residual", trajectory_index, trajectory_index)
    if identity != expected_identity:
        raise ValueError(
            f"Unexpected report rollout identity {identity!r}; "
            f"expected {expected_identity!r}."
        )
    for name, description in metadata.get("arrays", {}).items():
        if name not in arrays:
            raise ValueError(f"Metadata describes missing array {name!r}.")
        if list(arrays[name].shape) != description.get("shape"):
            raise ValueError(f"Metadata shape disagrees for array {name!r}.")
        if str(arrays[name].dtype) != description.get("dtype"):
            raise ValueError(f"Metadata dtype disagrees for array {name!r}.")
    comparisons = metadata.get("metric_comparison", {})
    if not comparisons:
        raise ValueError("Report rollout metadata has no scalar validation.")
    for name, comparison in comparisons.items():
        if comparison["absolute_difference"] > comparison["allowed_difference"]:
            raise ValueError(f"Stored scalar validation failed for {name!r}.")
        if not comparison["rounded_6_significant_equal"]:
            raise ValueError(f"Report-rounded scalar changed for {name!r}.")
    for path_key, hash_key in (
        ("dataset_path", "dataset_sha256"),
        ("checkpoint_path", "checkpoint_sha256"),
    ):
        source_path = paths.root / metadata[path_key]
        if not source_path.is_file() or _sha256(source_path) != metadata[hash_key]:
            raise ValueError(f"F1 provenance hash mismatch for {path_key!r}.")
    return RolloutBundle(arrays, metadata, npz_path, json_path)


def load_f1_inputs(paths: ReportPaths, trajectory_index: int) -> F1Inputs:
    """Load one report rollout plus canonical context and IC features."""
    bundle = load_rollout_bundle(paths, trajectory_index)
    context_path = paths.root / (
        "artifacts/rollouts/reported/allen_cahn/"
        "ood_initial_conditions/rollout_metrics.csv"
    )
    feature_path = paths.root / (
        "results/failure_analysis/runs/allen_cahn/"
        "ood_initial_conditions/trajectory_failure_features.csv"
    )
    context = _read_csv(context_path)
    require_columns(
        context,
        [
            "trajectory_index",
            "ic_kind",
            "model_relative_l2_final",
            "model_relative_l2_mean",
            "model_relative_l2_max",
        ],
    )
    if (
        len(context) != 64
        or context["trajectory_index"].nunique() != 64
        or context["trajectory_index"].duplicated().any()
    ):
        raise ValueError("F1 context must contain exactly 64 unique trajectories.")
    _require_finite(context, ["trajectory_index", "model_relative_l2_final"])
    features = _read_csv(feature_path)
    require_columns(
        features,
        [
            "trajectory_index",
            "ic_kind",
            "epsilon",
            "ic_param_min_mode",
            "ic_param_max_mode",
            "ic_param_spectral_decay",
            "hf_ratio_k_gt_18",
            "model_relative_l2_final",
            "model_relative_l2_mean",
            "model_relative_l2_max",
            "prediction_max_energy_increase",
        ],
    )
    feature = select_unique(
        features,
        {"trajectory_index": trajectory_index},
        source=feature_path.relative_to(paths.root).as_posix(),
    )
    context_row = select_unique(
        context,
        {"trajectory_index": trajectory_index},
        source=context_path.relative_to(paths.root).as_posix(),
    )
    for column in (
        "model_relative_l2_final",
        "model_relative_l2_mean",
        "model_relative_l2_max",
    ):
        if not np.isclose(float(feature[column]), float(context_row[column])):
            raise ValueError(f"F1 feature/context disagreement for {column}.")
    return F1Inputs(
        bundle=bundle,
        context=context,
        feature=feature,
        source_paths=(
            bundle.npz_path,
            bundle.json_path,
            context_path,
            feature_path,
        ),
    )
