"""Print Cahn--Hilliard mass-penalty rollout summaries.

This is an inspection helper for the mass-penalty ablation results. It walks
the rollout result tree and prints one readable block per rollout summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path(
    "results/evaluations/rollouts/ablations/mass_penalty/cahn_hilliard"
)

KEY_METRICS = [
    "checkpoint_path",
    "dataset_path",
    "split",
    "n_evaluated",
    "prediction_mode",
    "mass_projection",
    "epsilon_mean",
    "epsilon_min",
    "epsilon_max",
    "model_relative_l2_final_mean",
    "model_relative_l2_final_max",
    "model_relative_l2_mean_mean",
    "model_relative_l2_max_mean",
    "persistence_relative_l2_final_mean",
    "persistence_relative_l2_final_max",
    "model_mse_final_mean",
    "model_mse_final_max",
    "prediction_max_abs_mass_drift_mean",
    "prediction_max_abs_mass_drift_max",
    "reference_max_abs_mass_drift_mean",
    "reference_max_abs_mass_drift_max",
    "prediction_max_energy_increase_mean",
    "prediction_max_energy_increase_max",
    "reference_max_energy_increase_mean",
    "reference_max_energy_increase_max",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="Root directory containing lambda/seed/evaluation rollout folders.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Print every key from each rollout_summary.json instead of key metrics.",
    )
    return parser.parse_args()


def lambda_sort_value(name: str) -> tuple[int, str]:
    """Sort lambda_1, lambda_10, lambda_100 numerically when possible."""
    prefix = "lambda_"
    if name.startswith(prefix):
        value = name.removeprefix(prefix)
        if value.isdigit():
            return int(value), name
    return 10**9, name


def summary_labels(root: Path, path: Path) -> tuple[str, str, str]:
    """Return ``(lambda_name, seed_name, eval_name)`` for new and legacy layouts."""
    relative_parts = path.relative_to(root).parts

    if len(relative_parts) == 4:
        lambda_name, seed_name, eval_name, _ = relative_parts
        return lambda_name, seed_name, eval_name

    if len(relative_parts) == 3:
        lambda_name, eval_name, _ = relative_parts
        seed_name = "legacy"
        if "_seed" in lambda_name:
            lambda_prefix, seed_suffix = lambda_name.rsplit("_seed", maxsplit=1)
            lambda_name = lambda_prefix
            seed_name = f"seed{seed_suffix}"
        return lambda_name, seed_name, eval_name

    return "unknown", "unknown", str(path.parent.name)


def summary_sort_key(root: Path, path: Path) -> tuple[tuple[int, str], str, str, str]:
    """Sort by lambda, seed, eval name, then path."""
    lambda_name, seed_name, eval_name = summary_labels(root, path)
    return lambda_sort_value(lambda_name), seed_name, eval_name, str(path)


def format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6e}"
    return str(value)


def print_summary_block(
    root: Path,
    path: Path,
    summary: dict[str, Any],
    *,
    full: bool,
) -> None:
    lambda_name, seed_name, eval_name = summary_labels(root, path)

    print("=" * 100)
    print(f"{lambda_name} | {seed_name} | {eval_name}")
    print(f"path: {path}")
    print("=" * 100)

    keys = sorted(summary) if full else KEY_METRICS
    for key in keys:
        if key in summary:
            print(f"{key:42s} {format_value(summary[key])}")

    model = summary.get("model_relative_l2_final_mean")
    persistence = summary.get("persistence_relative_l2_final_mean")
    if isinstance(model, int | float) and isinstance(persistence, int | float):
        print(f"{'model_vs_persistence_final_relL2':42s} {model / persistence:.6e}")

    print()


def main() -> None:
    args = parse_args()
    root = args.root

    print(f"Rollout root: {root}")
    print(f"Exists: {root.exists()}")

    if not root.exists():
        raise SystemExit(f"Missing rollout root: {root}")

    summary_paths = sorted(
        root.glob("**/rollout_summary.json"),
        key=lambda path: summary_sort_key(root, path),
    )

    print(f"Found rollout summaries: {len(summary_paths)}")
    print()

    if not summary_paths:
        raise SystemExit("No rollout_summary.json files found.")

    for path in summary_paths:
        with path.open("r", encoding="utf-8") as f:
            summary = json.load(f)
        print_summary_block(root, path, summary, full=args.full)


if __name__ == "__main__":
    main()
