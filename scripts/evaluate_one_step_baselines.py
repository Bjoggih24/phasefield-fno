"""Evaluate simple non-neural one-step baselines on trajectory datasets."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from phaseops.data.generate import TrajectoryDataset, summarize_dataset
from phaseops.data.storage import load_trajectory_dataset

Array: TypeAlias = NDArray[np.float64]


def relative_l2_per_sample(
    prediction: NDArray[np.floating],
    target: NDArray[np.floating],
    *,
    eps: float = 1e-12,
) -> Array:
    """Compute relative L2 error for each sample."""
    pred = np.asarray(prediction, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)

    if pred.shape != tgt.shape:
        raise ValueError(
            f"prediction and target shapes differ: {pred.shape} vs {tgt.shape}."
        )
    if pred.ndim != 2:
        raise ValueError("prediction and target must have shape (n_samples, n_grid).")

    diff_norm = np.linalg.norm(pred - tgt, axis=1)
    target_norm = np.linalg.norm(tgt, axis=1)

    return diff_norm / np.maximum(target_norm, eps)


def global_relative_l2(
    prediction: NDArray[np.floating],
    target: NDArray[np.floating],
    *,
    eps: float = 1e-12,
) -> float:
    """
    Compute one global relative L2 error over all samples.

    This differs from ``mean(relative_l2_per_sample)``. The global version
    weights samples by their target norm, while the per-sample version gives
    every sample equal weight.
    """
    pred = np.asarray(prediction, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)

    if pred.shape != tgt.shape:
        raise ValueError(
            f"prediction and target shapes differ: {pred.shape} vs {tgt.shape}."
        )

    numerator = float(np.linalg.norm(pred - tgt))
    denominator = max(float(np.linalg.norm(tgt)), eps)

    return numerator / denominator


def mse(
    prediction: NDArray[np.floating],
    target: NDArray[np.floating],
) -> float:
    """Compute mean squared error."""
    pred = np.asarray(prediction, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)

    if pred.shape != tgt.shape:
        raise ValueError(
            f"prediction and target shapes differ: {pred.shape} vs {tgt.shape}."
        )

    return float(np.mean((pred - tgt) ** 2))


def make_one_step_arrays(
    dataset: TrajectoryDataset,
    trajectory_indices: NDArray[np.integer],
) -> tuple[Array, Array]:
    """
    Return flattened one-step input and target arrays for selected trajectories.

    Returns
    -------
    tuple
        ``(u_current, u_next)``, both with shape ``(n_samples, n_grid)``.
    """
    if trajectory_indices.ndim != 1:
        raise ValueError("trajectory_indices must be one-dimensional.")

    u_current = dataset.trajectories[trajectory_indices, :-1, :]
    u_next = dataset.trajectories[trajectory_indices, 1:, :]

    n_samples = u_current.shape[0] * u_current.shape[1]
    n_grid = dataset.trajectories.shape[-1]

    return (
        u_current.reshape(n_samples, n_grid),
        u_next.reshape(n_samples, n_grid),
    )


def baseline_predictions(
    u_current: NDArray[np.floating],
) -> dict[str, Array]:
    """Construct simple one-step baseline predictions."""
    current = np.asarray(u_current, dtype=np.float64)

    if current.ndim != 2:
        raise ValueError("u_current must have shape (n_samples, n_grid).")

    spatial_mean = np.mean(current, axis=1, keepdims=True)

    return {
        "persistence": current.copy(),
        "zero": np.zeros_like(current),
        "mean_field": np.repeat(spatial_mean, current.shape[1], axis=1),
    }


def evaluate_baselines_for_split(
    *,
    dataset: TrajectoryDataset,
    split_name: str,
    trajectory_indices: NDArray[np.integer],
) -> list[dict[str, Any]]:
    """Evaluate all simple baselines on one split."""
    u_current, u_next = make_one_step_arrays(dataset, trajectory_indices)
    predictions = baseline_predictions(u_current)

    rows: list[dict[str, Any]] = []

    for baseline_name, pred in predictions.items():
        rel_l2_values = relative_l2_per_sample(pred, u_next)

        rows.append(
            {
                "equation": dataset.equation,
                "split": split_name,
                "baseline": baseline_name,
                "n_trajectories": int(len(trajectory_indices)),
                "n_samples": int(u_current.shape[0]),
                "mse": mse(pred, u_next),
                "mean_relative_l2": float(np.mean(rel_l2_values)),
                "median_relative_l2": float(np.median(rel_l2_values)),
                "max_relative_l2": float(np.max(rel_l2_values)),
                "global_relative_l2": global_relative_l2(pred, u_next),
            }
        )

    return rows


def evaluate_one_step_baselines(dataset: TrajectoryDataset) -> list[dict[str, Any]]:
    """Evaluate simple baselines on train, validation, and test splits."""
    split_map = {
        "train": dataset.splits.train,
        "val": dataset.splits.val,
        "test": dataset.splits.test,
    }

    rows: list[dict[str, Any]] = []

    for split_name, trajectory_indices in split_map.items():
        rows.extend(
            evaluate_baselines_for_split(
                dataset=dataset,
                split_name=split_name,
                trajectory_indices=trajectory_indices,
            )
        )

    return rows


def print_dataset_summary(dataset: TrajectoryDataset) -> None:
    """Print a compact dataset summary."""
    summary = summarize_dataset(dataset)

    print()
    print("=" * 80)
    print("Dataset")
    print("=" * 80)
    print(f"equation:       {summary['equation']}")
    print(f"trajectories:   {dataset.trajectories.shape}")
    print(f"t range:        {float(dataset.t[0]):.6e} to {float(dataset.t[-1]):.6e}")
    print(
        f"epsilon range:  {summary['epsilon_min']:.6e} to {summary['epsilon_max']:.6e}"
    )
    print(f"ic counts:      {summary.get('ic_kind_counts', {})}")


def print_results(rows: list[dict[str, Any]]) -> None:
    """Print baseline results in a readable table."""
    print()
    print("=" * 80)
    print("One-step non-neural baselines")
    print("=" * 80)

    current_split = None

    for row in rows:
        if row["split"] != current_split:
            current_split = row["split"]
            print()
            print(f"[{current_split}]")

        print(
            f"  {row['baseline']:<12} "
            f"mse={row['mse']:.6e} | "
            f"mean_relL2={row['mean_relative_l2']:.6e} | "
            f"global_relL2={row['global_relative_l2']:.6e} | "
            f"median_relL2={row['median_relative_l2']:.6e} | "
            f"max_relL2={row['max_relative_l2']:.6e}"
        )


def save_json(path: str | Path, rows: list[dict[str, Any]]) -> None:
    """Save results as JSON."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, sort_keys=True)


def save_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    """Save results as CSV."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        raise ValueError("rows must be non-empty.")

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate simple one-step baselines on a trajectory dataset."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to a saved trajectory dataset .npz file.",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional path for saving results as JSON.",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Optional path for saving results as CSV.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print dataset details and the full baseline table.",
    )

    return parser.parse_args()


def main() -> None:
    """Run one-step baseline evaluation."""
    args = parse_args()

    dataset = load_trajectory_dataset(args.dataset)
    rows = evaluate_one_step_baselines(dataset)

    print(f"Evaluating one-step baselines: {args.dataset}")
    if args.verbose:
        print_dataset_summary(dataset)
        print_results(rows)

    if args.output_json is not None:
        save_json(args.output_json, rows)

    if args.output_csv is not None:
        save_csv(args.output_csv, rows)

    outputs = [path for path in (args.output_json, args.output_csv) if path]
    print(f"Completed one-step baseline evaluation: {len(rows)} result row(s).")
    if outputs:
        print(f"Outputs: {', '.join(outputs)}")


if __name__ == "__main__":
    main()
