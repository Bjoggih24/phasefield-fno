"""Analyze rollout failure modes by IC kind and spectral content.

This script joins rollout metrics with the original trajectory dataset metadata.
It is mainly useful for diagnosing OOD rollout failures, for example whether
errors are concentrated in one initial-condition family or correlated with
high-frequency initial spectral power.

Example, one rollout:
    python scripts/analyze_rollout_failure_modes.py \
        --rollout-dir \
            artifacts/rollouts/reported/allen_cahn/ood_initial_conditions \
        --dataset-path artifacts/datasets/allen_cahn/ood/initial_conditions.npz

Example, all residual rollout folders:
    python scripts/analyze_rollout_failure_modes.py \
        --analyze-all \
        --rollouts-root artifacts/rollouts/reported \
        --data-root artifacts/datasets
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from phaseops.data.storage import load_trajectory_dataset
from phaseops.paths import DEFAULT_PATHS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze rollout errors by IC kind and spectral content."
    )

    parser.add_argument(
        "--rollout-dir",
        type=Path,
        default=None,
        help="Directory containing rollout_metrics.csv for one rollout run.",
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=None,
        help=(
            "Path to the original trajectory dataset .npz file. "
            "If omitted, the script tries to infer it from --rollout-dir."
        ),
    )
    parser.add_argument(
        "--analyze-all",
        action="store_true",
        help="Analyze every rollout_metrics.csv found under --rollouts-root.",
    )
    parser.add_argument(
        "--rollouts-root",
        type=Path,
        default=DEFAULT_PATHS.artifacts_root / "rollouts/reported",
        help="Root directory containing rollout result folders.",
    )
    parser.add_argument(
        "--data-root",
        "--raw-root",
        dest="data_root",
        type=Path,
        default=DEFAULT_PATHS.artifacts_root / "datasets",
        help="Root directory containing reported, OOD, and development datasets.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output directory. Defaults to results/failure_analysis "
            "for --analyze-all, or its single-run area for one rollout."
        ),
    )
    parser.add_argument(
        "--metric-column",
        type=str,
        default="model_relative_l2_final",
        help="Metric used for ranking worst trajectories and correlations.",
    )
    parser.add_argument(
        "--high-frequency-cutoff",
        type=int,
        default=18,
        help="Fourier modes above this integer cutoff are treated as high-frequency.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Number of worst trajectories to save per rollout.",
    )
    parser.add_argument(
        "--show-table",
        action="store_true",
        help="Print per-run subgroup and correlation tables.",
    )

    return parser.parse_args()


def infer_dataset_path(rollout_dir: Path, data_root: Path) -> Path:
    """Infer dataset path from a rollout directory name.

    Examples
    --------
    artifacts/rollouts/reported/allen_cahn/id
        -> artifacts/datasets/allen_cahn/reported/mixture_large.npz

    artifacts/rollouts/reported/cahn_hilliard/ood_initial_conditions
        -> artifacts/datasets/cahn_hilliard/ood/initial_conditions.npz
    """
    equation = rollout_dir.parent.name
    name = rollout_dir.name

    if equation in {"allen_cahn", "cahn_hilliard"}:
        relative_paths = {
            "id": "reported/mixture_large.npz",
            "ood_epsilon_low": "ood/epsilon_low.npz",
            "ood_epsilon_high": "ood/epsilon_high.npz",
            "ood_initial_conditions": "ood/initial_conditions.npz",
        }
        relative_path = relative_paths.get(name)
        if relative_path is not None:
            return data_root / equation / relative_path

    # Backward-compatible fallback for the original flat rollout layout.
    prefixes = {
        "allen_cahn_residual_": "allen_cahn_",
        "cahn_hilliard_residual_": "cahn_hilliard_",
    }

    dataset_stem: str | None = None
    for prefix, replacement in prefixes.items():
        if name.startswith(prefix):
            dataset_stem = replacement + name[len(prefix) :]
            break

    if dataset_stem is None:
        raise ValueError(
            "Could not infer dataset path from rollout directory name "
            f"{rollout_dir.name!r}. Pass --dataset-path explicitly."
        )

    if dataset_stem.endswith("_id"):
        dataset_stem = dataset_stem[: -len("_id")]

    return data_root / f"{dataset_stem}.npz"


def get_trajectory_metadata(dataset: Any, trajectory_index: int) -> dict[str, Any]:
    """Return metadata dictionary for one trajectory, if available."""
    metadata = dataset.metadata.get("trajectory_metadata", [])

    if not isinstance(metadata, list):
        return {}

    for item in metadata:
        if not isinstance(item, dict):
            continue

        item_index = item.get("trajectory_index")
        if item_index is not None and int(item_index) == trajectory_index:
            return item

    if 0 <= trajectory_index < len(metadata):
        fallback = metadata[trajectory_index]
        if isinstance(fallback, dict):
            return fallback

    return {}


def flatten_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Flatten useful trajectory metadata into scalar columns."""
    initial_condition = metadata.get("initial_condition", {})
    if not isinstance(initial_condition, dict):
        initial_condition = {}

    parameters = initial_condition.get("parameters", {})
    if not isinstance(parameters, dict):
        parameters = {}

    row: dict[str, Any] = {
        "metadata_ic_kind": initial_condition.get("kind", "unknown"),
    }

    for key in ["epsilon", "mobility", "seed"]:
        value = metadata.get(key)
        if isinstance(value, int | float | str | bool) or value is None:
            row[f"metadata_{key}"] = value

    for key, value in parameters.items():
        if isinstance(value, int | float | str | bool) or value is None:
            row[f"ic_param_{key}"] = value

    return row


def spectral_features(u: np.ndarray, *, cutoff: int) -> dict[str, float | int]:
    """Reproduce the original failure analysis with unweighted real FFT bins.

    The support-distance features use Parseval weights instead. Here the
    dominant mode is the strongest positive-frequency bin, or zero if absent.
    """
    coeffs = np.fft.rfft(u)
    power = np.abs(coeffs) ** 2
    modes = np.arange(power.shape[0])
    total_power = float(np.sum(power))

    if total_power <= 0.0:
        high_power = 0.0
        high_frequency_ratio = 0.0
        spectral_centroid = 0.0
        dominant_mode = 0
    else:
        high_power = float(np.sum(power[cutoff + 1 :]))
        high_frequency_ratio = high_power / total_power
        spectral_centroid = float(np.sum(modes * power) / total_power)
        dominant_mode = int(np.argmax(power[1:]) + 1) if np.any(power[1:] > 0) else 0

    return {
        "initial_mean": float(np.mean(u)),
        "initial_std": float(np.std(u)),
        "initial_min": float(np.min(u)),
        "initial_max": float(np.max(u)),
        "initial_l2": float(np.linalg.norm(u)),
        "initial_max_abs": float(np.max(np.abs(u))),
        "total_fourier_power": total_power,
        f"high_fourier_power_k_gt_{cutoff}": high_power,
        f"hf_ratio_k_gt_{cutoff}": high_frequency_ratio,
        "spectral_centroid": spectral_centroid,
        "dominant_mode": dominant_mode,
    }


def flatten_columns(columns: pd.MultiIndex) -> list[str]:
    """Flatten pandas MultiIndex columns after groupby aggregation."""
    return ["_".join(str(part) for part in col if str(part)) for col in columns]


def metric_columns_for_groupby(df: pd.DataFrame, metric_column: str) -> list[str]:
    """Choose useful numeric columns for IC-kind summaries."""
    preferred = [
        metric_column,
        "model_relative_l2_mean",
        "model_relative_l2_max",
        "persistence_relative_l2_final",
        "model_over_persistence_final",
        "model_mse_final",
        "prediction_max_energy_increase",
        "prediction_max_abs_mass_drift",
        "reference_max_energy_increase",
        "reference_max_abs_mass_drift",
        "epsilon",
        "mobility",
        "spectral_centroid",
        "dominant_mode",
    ]

    preferred.extend([col for col in df.columns if col.startswith("hf_ratio_k_gt_")])

    seen: set[str] = set()
    result: list[str] = []
    for col in preferred:
        if col in df.columns and col not in seen:
            if pd.api.types.is_numeric_dtype(df[col]):
                result.append(col)
                seen.add(col)

    return result


def compute_correlations(
    df: pd.DataFrame,
    *,
    metric_column: str,
) -> pd.DataFrame:
    """Compute Pearson and Spearman correlations with the chosen metric."""
    if metric_column not in df.columns:
        raise ValueError(f"Metric column {metric_column!r} not found.")

    rows: list[dict[str, Any]] = []

    numeric_columns = [
        col
        for col in df.columns
        if pd.api.types.is_numeric_dtype(df[col]) and col != metric_column
    ]

    for col in numeric_columns:
        pair = df[[metric_column, col]].dropna()

        if len(pair) < 3:
            continue
        if pair[col].nunique() < 2:
            continue
        if pair[metric_column].nunique() < 2:
            continue

        rows.append(
            {
                "metric": metric_column,
                "feature": col,
                "n": int(len(pair)),
                "pearson": float(pair[metric_column].corr(pair[col], method="pearson")),
                "spearman": float(
                    pair[metric_column].corr(pair[col], method="spearman")
                ),
            }
        )

    result = pd.DataFrame(rows)
    if not result.empty:
        result["abs_pearson"] = result["pearson"].abs()
        result["abs_spearman"] = result["spearman"].abs()
        result = result.sort_values(
            ["abs_pearson", "abs_spearman"],
            ascending=False,
        )

    return result


def analyze_one_rollout(
    *,
    rollout_dir: Path,
    dataset_path: Path,
    output_dir: Path,
    metric_column: str,
    high_frequency_cutoff: int,
    top_k: int,
    show_table: bool = False,
) -> dict[str, Path | pd.DataFrame | dict[str, Any]]:
    """Analyze one rollout directory and write CSV outputs."""
    metrics_path = rollout_dir / "rollout_metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing rollout metrics: {metrics_path}")
    if not dataset_path.exists():
        raise FileNotFoundError(f"Missing dataset: {dataset_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_trajectory_dataset(dataset_path)
    df = pd.read_csv(metrics_path)

    if "trajectory_index" not in df.columns:
        raise ValueError(f"{metrics_path} must contain a trajectory_index column.")
    if metric_column not in df.columns:
        raise ValueError(f"{metrics_path} does not contain {metric_column!r}.")

    metadata_rows: list[dict[str, Any]] = []
    spectral_rows: list[dict[str, float | int]] = []

    for trajectory_index_raw in df["trajectory_index"]:
        trajectory_index = int(trajectory_index_raw)

        metadata = get_trajectory_metadata(dataset, trajectory_index)
        metadata_rows.append(flatten_metadata(metadata))

        u0 = dataset.trajectories[trajectory_index, 0]
        spectral_rows.append(spectral_features(u0, cutoff=high_frequency_cutoff))

    metadata_df = pd.DataFrame(metadata_rows)
    spectral_df = pd.DataFrame(spectral_rows)

    enriched = pd.concat(
        [df.reset_index(drop=True), metadata_df, spectral_df],
        axis=1,
    )

    if "ic_kind" not in enriched.columns:
        enriched["ic_kind"] = enriched["metadata_ic_kind"]
    else:
        enriched["ic_kind"] = enriched["ic_kind"].fillna(enriched["metadata_ic_kind"])
        enriched.loc[enriched["ic_kind"] == "", "ic_kind"] = enriched[
            "metadata_ic_kind"
        ]

    if "persistence_relative_l2_final" in enriched.columns:
        denominator = enriched["persistence_relative_l2_final"].replace(0.0, np.nan)
        enriched["model_over_persistence_final"] = enriched[metric_column] / denominator

    group_columns = metric_columns_for_groupby(enriched, metric_column)
    by_ic_kind = (
        enriched.groupby("ic_kind", dropna=False)[group_columns]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
    )
    by_ic_kind.columns = [
        col if isinstance(col, str) else "_".join(str(part) for part in col if part)
        for col in by_ic_kind.columns
    ]

    correlations = compute_correlations(enriched, metric_column=metric_column)

    worst = enriched.sort_values(metric_column, ascending=False).head(top_k)

    enriched_path = output_dir / "trajectory_failure_features.csv"
    by_ic_kind_path = output_dir / "by_ic_kind.csv"
    correlations_path = output_dir / "numeric_correlations.csv"
    worst_path = output_dir / "worst_trajectories.csv"
    summary_path = output_dir / "failure_analysis_summary.json"

    enriched.to_csv(enriched_path, index=False)
    by_ic_kind.to_csv(by_ic_kind_path, index=False)
    correlations.to_csv(correlations_path, index=False)
    worst.to_csv(worst_path, index=False)

    top_correlation: dict[str, Any] | None
    if correlations.empty:
        top_correlation = None
    else:
        top_correlation = correlations.iloc[0].to_dict()

    summary = {
        "rollout_dir": str(rollout_dir),
        "dataset_path": str(dataset_path),
        "metrics_path": str(metrics_path),
        "output_dir": str(output_dir),
        "metric_column": metric_column,
        "high_frequency_cutoff": high_frequency_cutoff,
        "n_trajectories_analyzed": int(len(enriched)),
        "equation": dataset.equation,
        "top_correlation": top_correlation,
        "outputs": {
            "trajectory_failure_features": str(enriched_path),
            "by_ic_kind": str(by_ic_kind_path),
            "numeric_correlations": str(correlations_path),
            "worst_trajectories": str(worst_path),
        },
    }

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Analyzed rollout: {rollout_dir}")
    print(f"Output: {output_dir}")
    if show_table:
        display_columns = [
            "ic_kind",
            f"{metric_column}_count",
            f"{metric_column}_mean",
            f"{metric_column}_median",
            f"{metric_column}_max",
        ]
        display_columns = [col for col in display_columns if col in by_ic_kind.columns]
        print("By IC kind:")
        print(by_ic_kind[display_columns].to_string(index=False))

        if not correlations.empty:
            print("Top correlations:")
            print(
                correlations[["feature", "pearson", "spearman", "n"]]
                .head(10)
                .to_string(index=False)
            )

    return {
        "enriched": enriched,
        "by_ic_kind": by_ic_kind,
        "correlations": correlations,
        "summary": summary,
        "output_dir": output_dir,
    }


def find_rollout_dirs(rollouts_root: Path) -> list[Path]:
    """Find rollout directories below rollouts_root."""
    return [
        metrics_path.parent
        for metrics_path in sorted(rollouts_root.rglob("rollout_metrics.csv"))
    ]


def analyze_all(args: argparse.Namespace) -> None:
    """Analyze all rollout folders under args.rollouts_root."""
    output_root = args.output_dir or DEFAULT_PATHS.results_root / "failure_analysis"
    combined_output_dir = output_root / "combined"
    runs_output_dir = output_root / "runs"
    output_root.mkdir(parents=True, exist_ok=True)
    combined_output_dir.mkdir(parents=True, exist_ok=True)
    runs_output_dir.mkdir(parents=True, exist_ok=True)

    all_enriched: list[pd.DataFrame] = []
    all_by_ic_kind: list[pd.DataFrame] = []
    all_correlations: list[pd.DataFrame] = []
    run_summaries: list[dict[str, Any]] = []

    rollout_dirs = find_rollout_dirs(args.rollouts_root)
    if not rollout_dirs:
        raise FileNotFoundError(
            f"No rollout_metrics.csv files found under {args.rollouts_root}"
        )

    for rollout_dir in rollout_dirs:
        try:
            dataset_path = infer_dataset_path(rollout_dir, args.data_root)
        except ValueError as exc:
            print(f"Skipping {rollout_dir}: {exc}")
            continue

        if not dataset_path.exists():
            print(
                f"Skipping {rollout_dir}: inferred dataset does not exist: "
                f"{dataset_path}"
            )
            continue

        relative_rollout_dir = rollout_dir.relative_to(args.rollouts_root)
        run_output_dir = runs_output_dir / relative_rollout_dir

        result = analyze_one_rollout(
            rollout_dir=rollout_dir,
            dataset_path=dataset_path,
            output_dir=run_output_dir,
            metric_column=args.metric_column,
            high_frequency_cutoff=args.high_frequency_cutoff,
            top_k=args.top_k,
            show_table=args.show_table,
        )

        enriched = result["enriched"].copy()
        by_ic_kind = result["by_ic_kind"].copy()
        correlations = result["correlations"].copy()
        summary = dict(result["summary"])

        enriched.insert(0, "rollout_name", rollout_dir.name)
        by_ic_kind.insert(0, "rollout_name", rollout_dir.name)

        if not correlations.empty:
            correlations.insert(0, "rollout_name", rollout_dir.name)

        all_enriched.append(enriched)
        all_by_ic_kind.append(by_ic_kind)
        all_correlations.append(correlations)
        run_summaries.append(summary)

    if not all_enriched:
        raise RuntimeError("No rollout directories were successfully analyzed.")

    combined_enriched = pd.concat(all_enriched, ignore_index=True)
    combined_by_ic_kind = pd.concat(all_by_ic_kind, ignore_index=True)

    combined_enriched.to_csv(
        combined_output_dir / "trajectory_failure_features.csv",
        index=False,
    )
    combined_by_ic_kind.to_csv(
        combined_output_dir / "by_ic_kind.csv",
        index=False,
    )

    nonempty_correlations = [df for df in all_correlations if not df.empty]
    if nonempty_correlations:
        combined_correlations = pd.concat(nonempty_correlations, ignore_index=True)
    else:
        combined_correlations = pd.DataFrame()

    combined_correlations.to_csv(
        combined_output_dir / "numeric_correlations.csv",
        index=False,
    )

    summary_path = combined_output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "rollouts_root": str(args.rollouts_root),
                "data_root": str(args.data_root),
                "output_root": str(output_root),
                "metric_column": args.metric_column,
                "high_frequency_cutoff": args.high_frequency_cutoff,
                "n_runs_analyzed": len(run_summaries),
                "runs": run_summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Completed combined failure-mode analysis: {len(run_summaries)} runs.")
    print(f"Summary: {summary_path}")


def main() -> None:
    args = parse_args()

    if args.analyze_all:
        analyze_all(args)
        return

    if args.rollout_dir is None:
        raise ValueError("Pass --rollout-dir, or use --analyze-all.")

    dataset_path = args.dataset_path
    if dataset_path is None:
        dataset_path = infer_dataset_path(args.rollout_dir, args.data_root)

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = (
            DEFAULT_PATHS.results_root
            / "failure_analysis/single"
            / args.rollout_dir.parent.name
            / args.rollout_dir.name
        )

    analyze_one_rollout(
        rollout_dir=args.rollout_dir,
        dataset_path=dataset_path,
        output_dir=output_dir,
        metric_column=args.metric_column,
        high_frequency_cutoff=args.high_frequency_cutoff,
        top_k=args.top_k,
        show_table=args.show_table,
    )


if __name__ == "__main__":
    main()
