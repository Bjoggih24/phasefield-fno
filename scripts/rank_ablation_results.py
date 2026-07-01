"""Rank and filter generated ablation summary tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

DEFAULT_SUMMARY_DIR = Path("results/analysis/ablation_summaries")

DEFAULT_METRICS = {
    "one_step": "best_relative_l2",
    "rollouts": "model_relative_l2_final_mean",
}

DISPLAY_COLUMNS = {
    "one_step": [
        "ablation",
        "equation",
        "variant",
        "seed",
        "best_relative_l2",
        "best_data_loss",
        "best_mass_loss",
        "best_gradient_loss",
        "best_checkpoint_epoch",
    ],
    "rollouts": [
        "ablation",
        "equation",
        "variant",
        "seed",
        "eval_dataset",
        "model_relative_l2_final_mean",
        "model_over_persistence_final_rel_l2",
        "prediction_max_abs_mass_drift_mean",
        "prediction_max_energy_increase_mean",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary-dir",
        type=Path,
        default=DEFAULT_SUMMARY_DIR,
        help="Directory produced by scripts/summarize_ablation_results.py.",
    )
    parser.add_argument(
        "--table",
        choices=["one_step", "rollouts"],
        default="rollouts",
        help="Which detailed per-seed table to rank.",
    )
    parser.add_argument(
        "--metric",
        default=None,
        help="Metric column to sort by. Defaults depend on --table.",
    )
    parser.add_argument("--equation", default=None, help="Optional equation filter.")
    parser.add_argument(
        "--eval-dataset",
        default=None,
        help="Optional rollout evaluation dataset filter.",
    )
    parser.add_argument("--ablation", default=None, help="Optional ablation filter.")
    parser.add_argument("--variant", default=None, help="Optional variant filter.")
    parser.add_argument("--top", type=int, default=20, help="Number of rows to print.")
    parser.add_argument(
        "--descending",
        action="store_true",
        help="Sort largest-to-smallest instead of smallest-to-largest.",
    )
    return parser.parse_args()


def table_path(summary_dir: Path, table: str) -> Path:
    if table == "one_step":
        return summary_dir / "one_step_by_seed.csv"
    if table == "rollouts":
        return summary_dir / "rollouts_by_seed.csv"
    raise ValueError(f"Unknown table {table!r}.")


def apply_filters(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = df.copy()

    filters = {
        "equation": args.equation,
        "eval_dataset": args.eval_dataset,
        "ablation": args.ablation,
        "variant": args.variant,
    }

    for column, value in filters.items():
        if value is None:
            continue
        if column not in out.columns:
            raise ValueError(f"Cannot filter by missing column {column!r}.")
        out = out[out[column].astype(str) == value]

    return out


def main() -> None:
    args = parse_args()
    path = table_path(args.summary_dir, args.table)

    if not path.exists():
        raise SystemExit(
            f"Missing summary table: {path}\n"
            "Run: .venv/bin/python scripts/summarize_ablation_results.py"
        )

    df = pd.read_csv(path)
    df = apply_filters(df, args)

    metric = args.metric or DEFAULT_METRICS[args.table]
    if metric not in df.columns:
        raise SystemExit(
            f"Metric {metric!r} is not in {path}.\n"
            f"Available columns: {list(df.columns)}"
        )

    ranked = df.sort_values(metric, ascending=not args.descending)
    columns = [column for column in DISPLAY_COLUMNS[args.table] if column in ranked]

    print(f"Table: {path}")
    print(f"Rows after filters: {len(ranked)}")
    print(f"Sorted by: {metric} ({'descending' if args.descending else 'ascending'})")
    print()

    if ranked.empty:
        print("No rows matched the filters.")
        return

    print(ranked[columns].head(args.top).to_string(index=False))


if __name__ == "__main__":
    main()
