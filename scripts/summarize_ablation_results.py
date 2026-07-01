"""Summarize one-step and rollout ablation results.

This script is meant for inspection after ablation sweeps. It scans the
standard results folders, builds tidy CSV tables, writes compact Markdown
tables, and prints the most useful rollups to the terminal.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_MODELS_ROOT = Path("results/models/ablations")
DEFAULT_ROLLOUTS_ROOT = Path("results/evaluations/rollouts/ablations")
DEFAULT_COMPARISONS_ROOT = Path("results/evaluations/comparisons/ablations")
DEFAULT_OUTPUT_DIR = Path("results/analysis/ablation_summaries")

ONE_STEP_AGG_METRICS = [
    "best_loss",
    "best_data_loss",
    "best_mass_loss",
    "best_gradient_loss",
    "best_relative_l2",
    "last_relative_l2",
]

ROLLOUT_AGG_METRICS = [
    "model_relative_l2_final_mean",
    "model_relative_l2_final_max",
    "model_relative_l2_mean_mean",
    "model_relative_l2_max_mean",
    "model_over_persistence_final_rel_l2",
    "prediction_max_abs_mass_drift_mean",
    "prediction_max_abs_mass_drift_max",
    "prediction_max_energy_increase_mean",
    "prediction_max_energy_increase_max",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models-root",
        type=Path,
        default=DEFAULT_MODELS_ROOT,
        help="Root containing ablation model folders.",
    )
    parser.add_argument(
        "--rollouts-root",
        type=Path,
        default=DEFAULT_ROLLOUTS_ROOT,
        help="Root containing ablation rollout evaluation folders.",
    )
    parser.add_argument(
        "--comparisons-root",
        type=Path,
        default=DEFAULT_COMPARISONS_ROOT,
        help="Root containing existing ablation comparison CSVs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where summary CSV/Markdown files will be written.",
    )
    parser.add_argument(
        "--print-top",
        type=int,
        default=20,
        help="Number of rows to print for ranked terminal summaries.",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Print summaries without writing files.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}.")

    return data


def seed_from_name(name: str) -> int | None:
    match = re.fullmatch(r"seed(\d+)", name)
    if match is None:
        return None
    return int(match.group(1))


def variant_sort_value(variant: str) -> tuple[str, float, str]:
    """Sort lambda_1, gradient_0p1, etc. numerically when possible."""
    for prefix in ("lambda_", "gradient_"):
        if variant.startswith(prefix):
            raw = variant.removeprefix(prefix).replace("p", ".")
            try:
                return prefix, float(raw), variant
            except ValueError:
                pass
    return variant, math.inf, variant


def infer_model_labels(root: Path, metrics_path: Path) -> dict[str, Any]:
    relative = metrics_path.relative_to(root)
    parts = relative.parts

    if len(parts) < 4:
        raise ValueError(f"Unexpected model metrics path: {metrics_path}")

    ablation = parts[0]
    equation = parts[1]
    seed_name = parts[-2]
    variant_parts = parts[2:-2]
    variant = "/".join(variant_parts) if variant_parts else ablation

    return {
        "ablation": ablation,
        "equation": equation,
        "variant": variant,
        "seed": seed_from_name(seed_name),
    }


def infer_rollout_labels(root: Path, summary_path: Path) -> dict[str, Any]:
    relative = summary_path.relative_to(root)
    parts = relative.parts

    if len(parts) < 4:
        raise ValueError(f"Unexpected rollout summary path: {summary_path}")

    ablation = parts[0]
    equation = parts[1]
    eval_dataset = parts[-2]
    seed_name = parts[-3]
    variant_parts = parts[2:-3]
    variant = "/".join(variant_parts) if variant_parts else ablation

    return {
        "ablation": ablation,
        "equation": equation,
        "variant": variant,
        "seed": seed_from_name(seed_name),
        "eval_dataset": eval_dataset,
    }


def safe_ratio(numerator: Any, denominator: Any) -> float | None:
    try:
        num = float(numerator)
        den = float(denominator)
    except (TypeError, ValueError):
        return None

    if den == 0.0:
        return None

    return num / den


def collect_one_step_rows(models_root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for metrics_path in sorted(models_root.glob("**/test_metrics_summary.json")):
        labels = infer_model_labels(models_root, metrics_path)
        metrics = load_json(metrics_path)

        run_dir = metrics_path.parent
        config_path = run_dir / "training_config_resolved.json"
        config = load_json(config_path) if config_path.exists() else {}

        best = metrics.get("best_test_metrics", {})
        last = metrics.get("last_test_metrics", {})
        loss_config = config.get("loss", {})
        model_config = config.get("model", {})

        row = {
            **labels,
            "dataset_path": config.get("dataset_path"),
            "output_dir": config.get("output_dir", str(run_dir)),
            "prediction_mode": config.get("prediction_mode"),
            "data_weight": loss_config.get("data_weight"),
            "mass_weight": loss_config.get("mass_weight"),
            "gradient_weight": loss_config.get("gradient_weight"),
            "modes": model_config.get("modes"),
            "width": model_config.get("width"),
            "n_layers": model_config.get("n_layers"),
            "best_checkpoint_epoch": metrics.get("best_checkpoint_epoch"),
            "last_checkpoint_epoch": metrics.get("last_checkpoint_epoch"),
            "selected_checkpoint": metrics.get("selected_checkpoint"),
            "best_loss": best.get("loss"),
            "best_data_loss": best.get("data_loss"),
            "best_mass_loss": best.get("mass_loss"),
            "best_gradient_loss": best.get("gradient_loss"),
            "best_relative_l2": best.get("relative_l2"),
            "last_loss": last.get("loss"),
            "last_data_loss": last.get("data_loss"),
            "last_mass_loss": last.get("mass_loss"),
            "last_gradient_loss": last.get("gradient_loss"),
            "last_relative_l2": last.get("relative_l2"),
            "metrics_path": str(metrics_path),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    return sort_ablation_table(df)


def collect_rollout_rows(rollouts_root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for summary_path in sorted(rollouts_root.glob("**/rollout_summary.json")):
        labels = infer_rollout_labels(rollouts_root, summary_path)
        summary = load_json(summary_path)

        model_final = summary.get("model_relative_l2_final_mean")
        persistence_final = summary.get("persistence_relative_l2_final_mean")

        row = {
            **labels,
            "split": summary.get("split"),
            "n_evaluated": summary.get("n_evaluated"),
            "checkpoint_epoch": summary.get("checkpoint_epoch"),
            "checkpoint_path": summary.get("checkpoint_path"),
            "dataset_path": summary.get("dataset_path"),
            "prediction_mode": summary.get("prediction_mode"),
            "mass_projection": summary.get("mass_projection"),
            "epsilon_mean": summary.get("epsilon_mean"),
            "epsilon_max": summary.get("epsilon_max"),
            "model_mse_final_mean": summary.get("model_mse_final_mean"),
            "model_mse_final_max": summary.get("model_mse_final_max"),
            "model_relative_l2_final_mean": model_final,
            "model_relative_l2_final_max": summary.get(
                "model_relative_l2_final_max"
            ),
            "model_relative_l2_mean_mean": summary.get(
                "model_relative_l2_mean_mean"
            ),
            "model_relative_l2_max_mean": summary.get(
                "model_relative_l2_max_mean"
            ),
            "persistence_relative_l2_final_mean": persistence_final,
            "persistence_relative_l2_final_max": summary.get(
                "persistence_relative_l2_final_max"
            ),
            "model_over_persistence_final_rel_l2": safe_ratio(
                model_final,
                persistence_final,
            ),
            "prediction_max_abs_mass_drift_mean": summary.get(
                "prediction_max_abs_mass_drift_mean"
            ),
            "prediction_max_abs_mass_drift_max": summary.get(
                "prediction_max_abs_mass_drift_max"
            ),
            "reference_max_abs_mass_drift_mean": summary.get(
                "reference_max_abs_mass_drift_mean"
            ),
            "prediction_max_energy_increase_mean": summary.get(
                "prediction_max_energy_increase_mean"
            ),
            "prediction_max_energy_increase_max": summary.get(
                "prediction_max_energy_increase_max"
            ),
            "reference_max_energy_increase_mean": summary.get(
                "reference_max_energy_increase_mean"
            ),
            "summary_path": str(summary_path),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    return sort_ablation_table(df)


def collect_comparison_rows(comparisons_root: Path) -> dict[str, pd.DataFrame]:
    frames: dict[str, list[pd.DataFrame]] = {
        "comparison_by_seed": [],
        "comparison_mean_std": [],
        "comparison_delta": [],
    }

    for csv_path in sorted(comparisons_root.glob("**/*.csv")):
        name = csv_path.name
        if name == "comparison_by_seed.csv":
            key = "comparison_by_seed"
        elif name == "comparison_mean_std.csv":
            key = "comparison_mean_std"
        elif name.startswith("comparison_delta_vs_"):
            key = "comparison_delta"
        else:
            continue

        df = pd.read_csv(csv_path)
        df.insert(0, "source_csv", str(csv_path))
        frames[key].append(df)

    return {
        key: pd.concat(value, ignore_index=True) if value else pd.DataFrame()
        for key, value in frames.items()
    }


def sort_ablation_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["_variant_prefix"] = out["variant"].map(
        lambda value: variant_sort_value(str(value))[0]
    )
    out["_variant_number"] = out["variant"].map(
        lambda value: variant_sort_value(str(value))[1]
    )
    out["_variant_name"] = out["variant"].astype(str)

    sort_columns = [
        "ablation",
        "equation",
        "_variant_prefix",
        "_variant_number",
        "_variant_name",
        "seed",
    ]
    if "eval_dataset" in out.columns:
        sort_columns.append("eval_dataset")

    sort_columns = [column for column in sort_columns if column in out.columns]
    out = out.sort_values(sort_columns, na_position="last").reset_index(drop=True)
    return out.drop(columns=["_variant_prefix", "_variant_number", "_variant_name"])


def aggregate_table(
    df: pd.DataFrame,
    *,
    group_columns: list[str],
    metrics: list[str],
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    available_metrics = [metric for metric in metrics if metric in df.columns]
    if not available_metrics:
        return pd.DataFrame()

    aggregate = (
        df.groupby(group_columns, dropna=False)[available_metrics]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    aggregate.columns = [
        "_".join(col).rstrip("_") if isinstance(col, tuple) else col
        for col in aggregate.columns
    ]

    return sort_ablation_table(aggregate)


def best_rollouts_by_eval(rollouts: pd.DataFrame) -> pd.DataFrame:
    if rollouts.empty:
        return pd.DataFrame()

    sort_columns = [
        "equation",
        "eval_dataset",
        "model_relative_l2_final_mean",
        "prediction_max_abs_mass_drift_mean",
        "prediction_max_energy_increase_mean",
    ]
    ranked = rollouts.sort_values(sort_columns, na_position="last")
    return (
        ranked.groupby(["equation", "eval_dataset"], dropna=False)
        .head(1)
        .reset_index(drop=True)
    )


def format_number(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "" if value is None else str(value)

    if math.isnan(number):
        return ""
    if number == 0.0:
        return "0"
    if abs(number) < 1e-3 or abs(number) >= 1e3:
        return f"{number:.3e}"
    return f"{number:.6f}"


def format_cell(column: str, value: Any) -> str:
    integer_columns = {
        "seed",
        "n_evaluated",
        "checkpoint_epoch",
        "best_checkpoint_epoch",
        "last_checkpoint_epoch",
    }

    if column in integer_columns:
        try:
            return str(int(value))
        except (TypeError, ValueError):
            return ""

    return format_number(value)


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    if df.empty:
        return "_No rows found._\n"

    available = [column for column in columns if column in df.columns]
    lines = [
        "| " + " | ".join(available) + " |",
        "| " + " | ".join(["---"] * len(available)) + " |",
    ]

    for _, row in df[available].iterrows():
        values = [format_cell(column, row[column]) for column in available]
        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines) + "\n"


def write_table(df: pd.DataFrame, path: Path, *, no_write: bool) -> None:
    if no_write:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def write_text(text: str, path: Path, *, no_write: bool) -> None:
    if no_write:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def print_section(
    title: str,
    df: pd.DataFrame,
    columns: list[str],
    *,
    limit: int,
) -> None:
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)
    if df.empty:
        print("No rows found.")
        return
    print(df[columns].head(limit).to_string(index=False))


def main() -> None:
    args = parse_args()

    one_step = collect_one_step_rows(args.models_root)
    rollouts = collect_rollout_rows(args.rollouts_root)
    comparisons = collect_comparison_rows(args.comparisons_root)

    one_step_agg = aggregate_table(
        one_step,
        group_columns=["ablation", "equation", "variant"],
        metrics=ONE_STEP_AGG_METRICS,
    )
    rollout_agg = aggregate_table(
        rollouts,
        group_columns=["ablation", "equation", "variant", "eval_dataset"],
        metrics=ROLLOUT_AGG_METRICS,
    )
    rollout_best = best_rollouts_by_eval(rollouts)

    output_dir = args.output_dir
    write_table(one_step, output_dir / "one_step_by_seed.csv", no_write=args.no_write)
    write_table(
        one_step_agg,
        output_dir / "one_step_mean_std.csv",
        no_write=args.no_write,
    )
    write_table(rollouts, output_dir / "rollouts_by_seed.csv", no_write=args.no_write)
    write_table(
        rollout_agg,
        output_dir / "rollouts_mean_std.csv",
        no_write=args.no_write,
    )
    write_table(
        rollout_best,
        output_dir / "rollout_best_by_eval.csv",
        no_write=args.no_write,
    )

    for name, df in comparisons.items():
        write_table(df, output_dir / f"{name}_all.csv", no_write=args.no_write)

    write_text(
        markdown_table(
            one_step_agg,
            [
                "ablation",
                "equation",
                "variant",
                "best_relative_l2_mean",
                "best_relative_l2_std",
                "best_data_loss_mean",
                "best_mass_loss_mean",
                "best_gradient_loss_mean",
            ],
        ),
        output_dir / "one_step_mean_std.md",
        no_write=args.no_write,
    )
    write_text(
        markdown_table(
            rollout_agg,
            [
                "ablation",
                "equation",
                "variant",
                "eval_dataset",
                "model_relative_l2_final_mean_mean",
                "model_relative_l2_final_mean_std",
                "model_over_persistence_final_rel_l2_mean",
                "prediction_max_abs_mass_drift_mean_mean",
                "prediction_max_energy_increase_mean_mean",
            ],
        ),
        output_dir / "rollouts_mean_std.md",
        no_write=args.no_write,
    )
    write_text(
        markdown_table(
            rollout_best,
            [
                "equation",
                "eval_dataset",
                "ablation",
                "variant",
                "seed",
                "model_relative_l2_final_mean",
                "model_over_persistence_final_rel_l2",
                "prediction_max_abs_mass_drift_mean",
                "prediction_max_energy_increase_mean",
                "summary_path",
            ],
        ),
        output_dir / "rollout_best_by_eval.md",
        no_write=args.no_write,
    )

    print(f"One-step runs found: {len(one_step)}")
    print(f"Rollout summaries found: {len(rollouts)}")
    print(f"Output directory: {output_dir}")

    print_section(
        "One-step mean/std by ablation",
        one_step_agg,
        [
            "ablation",
            "equation",
            "variant",
            "best_relative_l2_mean",
            "best_relative_l2_std",
            "best_data_loss_mean",
            "best_mass_loss_mean",
            "best_gradient_loss_mean",
        ],
        limit=args.print_top,
    )
    print_section(
        "Best rollout per equation/evaluation set",
        rollout_best,
        [
            "equation",
            "eval_dataset",
            "ablation",
            "variant",
            "seed",
            "model_relative_l2_final_mean",
            "model_over_persistence_final_rel_l2",
            "prediction_max_abs_mass_drift_mean",
            "prediction_max_energy_increase_mean",
        ],
        limit=args.print_top,
    )
    print_section(
        "Rollout mean/std by ablation and evaluation set",
        rollout_agg,
        [
            "ablation",
            "equation",
            "variant",
            "eval_dataset",
            "model_relative_l2_final_mean_mean",
            "model_relative_l2_final_mean_std",
            "model_over_persistence_final_rel_l2_mean",
            "prediction_max_abs_mass_drift_mean_mean",
            "prediction_max_energy_increase_mean_mean",
        ],
        limit=args.print_top,
    )


if __name__ == "__main__":
    main()
