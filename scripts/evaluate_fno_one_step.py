"""Evaluate a trained FNO checkpoint on one-step prediction."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np
import torch
from numpy.typing import NDArray

from phaseops.data.storage import load_trajectory_dataset
from phaseops.training.checkpoints import load_fno_checkpoint
from phaseops.training.supervised import (
    PredictionMode,
    build_one_step_config,
    resolve_device,
    validate_prediction_mode,
)

Array: TypeAlias = NDArray[np.float64]
SplitChoice = Literal["train", "val", "test", "all", "all_splits"]


def relative_l2_per_sample(
    prediction: NDArray[np.floating],
    target: NDArray[np.floating],
    *,
    eps: float = 1e-12,
) -> Array:
    """Compute relative L2 error for each one-step sample."""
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
    """Compute one global relative L2 error over all one-step samples."""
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


def split_indices(dataset: Any, split: str) -> NDArray[np.int64]:
    """Return trajectory indices for a split name."""
    if split == "train":
        return dataset.splits.train
    if split == "val":
        return dataset.splits.val
    if split == "test":
        return dataset.splits.test
    if split == "all":
        return np.arange(dataset.n_trajectories, dtype=np.int64)

    raise ValueError(f"Unknown split {split!r}.")


def make_one_step_arrays(
    dataset: Any,
    trajectory_indices: NDArray[np.integer],
) -> tuple[Array, Array, Array, Array, Array]:
    """
    Return flattened one-step arrays for selected trajectories.

    Returns
    -------
    tuple
        ``(u_current, u_next, x, epsilons, mobilities)`` where

        - ``u_current`` has shape ``(n_samples, n_grid)``
        - ``u_next`` has shape ``(n_samples, n_grid)``
        - ``x`` has shape ``(n_grid,)``
        - ``epsilons`` has shape ``(n_samples,)``
        - ``mobilities`` has shape ``(n_samples,)``
    """
    if trajectory_indices.ndim != 1:
        raise ValueError("trajectory_indices must be one-dimensional.")

    u_current = dataset.trajectories[trajectory_indices, :-1, :]
    u_next = dataset.trajectories[trajectory_indices, 1:, :]

    n_trajectories = u_current.shape[0]
    n_steps = u_current.shape[1]
    n_grid = u_current.shape[2]
    n_samples = n_trajectories * n_steps

    epsilons = np.repeat(dataset.epsilons[trajectory_indices], n_steps)
    mobilities = np.repeat(dataset.mobilities[trajectory_indices], n_steps)

    return (
        u_current.reshape(n_samples, n_grid).astype(np.float64),
        u_next.reshape(n_samples, n_grid).astype(np.float64),
        np.asarray(dataset.x, dtype=np.float64),
        epsilons.astype(np.float64),
        mobilities.astype(np.float64),
    )


def build_model_inputs(
    *,
    u_current: NDArray[np.floating],
    x: NDArray[np.floating],
    epsilons: NDArray[np.floating],
    mobilities: NDArray[np.floating],
    one_step_config: Any,
) -> Array:
    """Build model input array with shape (n_samples, n_grid, n_channels)."""
    current = np.asarray(u_current, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    eps_arr = np.asarray(epsilons, dtype=np.float64)
    mob_arr = np.asarray(mobilities, dtype=np.float64)

    if current.ndim != 2:
        raise ValueError("u_current must have shape (n_samples, n_grid).")
    if x_arr.shape != (current.shape[1],):
        raise ValueError("x must have shape (n_grid,).")
    if eps_arr.shape != (current.shape[0],):
        raise ValueError("epsilons must have shape (n_samples,).")
    if mob_arr.shape != (current.shape[0],):
        raise ValueError("mobilities must have shape (n_samples,).")

    n_samples, n_grid = current.shape

    channels: list[Array] = [current[:, :, None]]

    if one_step_config.include_x:
        x_channel = np.broadcast_to(x_arr[None, :, None], (n_samples, n_grid, 1))
        channels.append(x_channel.astype(np.float64))

    if one_step_config.include_epsilon:
        epsilon_channel = np.broadcast_to(
            eps_arr[:, None, None],
            (n_samples, n_grid, 1),
        )
        channels.append(epsilon_channel.astype(np.float64))

    if one_step_config.include_mobility:
        mobility_channel = np.broadcast_to(
            mob_arr[:, None, None],
            (n_samples, n_grid, 1),
        )
        channels.append(mobility_channel.astype(np.float64))

    return np.concatenate(channels, axis=-1).astype(np.float64)


def infer_one_step_config_raw(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Infer one-step input settings from a checkpoint if available."""
    training_config = checkpoint.get("training_config", {})

    if isinstance(training_config, dict):
        one_step = training_config.get("one_step", {})
        if isinstance(one_step, dict):
            return dict(one_step)

    return {
        "include_x": True,
        "include_epsilon": True,
        "include_mobility": False,
    }


def infer_prediction_mode(checkpoint: dict[str, Any]) -> PredictionMode:
    """Infer prediction mode from checkpoint training config."""
    training_config = checkpoint.get("training_config", {})

    if isinstance(training_config, dict):
        if "prediction_mode" in training_config:
            return validate_prediction_mode(str(training_config["prediction_mode"]))

        nested_training = training_config.get("training", {})
        if isinstance(nested_training, dict) and "prediction_mode" in nested_training:
            return validate_prediction_mode(str(nested_training["prediction_mode"]))

    return "direct"


@torch.no_grad()
def predict_one_step_batches(
    *,
    model: torch.nn.Module,
    inputs: NDArray[np.floating],
    batch_size: int,
    device: torch.device,
) -> Array:
    """Evaluate model on input batches and return predictions."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if inputs.ndim != 3:
        raise ValueError("inputs must have shape (n_samples, n_grid, n_channels).")

    model.eval()

    predictions: list[Array] = []

    for start in range(0, inputs.shape[0], batch_size):
        stop = min(start + batch_size, inputs.shape[0])

        batch = torch.as_tensor(
            inputs[start:stop],
            dtype=torch.float32,
            device=device,
        )

        output = model(batch)

        if output.ndim != 3 or output.shape[-1] != 1:
            raise ValueError(
                "Expected model output shape (batch, n_grid, 1), got "
                f"{tuple(output.shape)}."
            )

        predictions.append(output.squeeze(-1).detach().cpu().numpy().astype(np.float64))

    return np.concatenate(predictions, axis=0)


def apply_prediction_mode_numpy(
    *,
    raw_predictions: NDArray[np.floating],
    u_current: NDArray[np.floating],
    prediction_mode: PredictionMode,
) -> Array:
    """Convert raw model output into next-state prediction."""
    raw = np.asarray(raw_predictions, dtype=np.float64)
    current = np.asarray(u_current, dtype=np.float64)

    if raw.shape != current.shape:
        raise ValueError(
            "raw_predictions and u_current shapes differ: "
            f"{raw.shape} vs {current.shape}."
        )

    if prediction_mode == "direct":
        return raw

    if prediction_mode == "residual":
        return (current + raw).astype(np.float64)

    if prediction_mode == "mean_free_residual":
        mean_free_raw = raw - np.mean(raw, axis=1, keepdims=True)
        return (current + mean_free_raw).astype(np.float64)

    raise ValueError(f"Unknown prediction_mode {prediction_mode!r}.")


def evaluate_checkpoint_on_split(
    *,
    dataset: Any,
    model: torch.nn.Module,
    checkpoint: dict[str, Any],
    checkpoint_path: str,
    split: str,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate one checkpoint on one dataset split."""
    indices = split_indices(dataset, split)
    u_current, u_next, x, epsilons, mobilities = make_one_step_arrays(dataset, indices)

    one_step_config_raw = infer_one_step_config_raw(checkpoint)
    one_step_config = build_one_step_config(one_step_config_raw)
    prediction_mode = infer_prediction_mode(checkpoint)

    if prediction_mode == "mean_free_residual" and dataset.equation != "cahn_hilliard":
        raise ValueError(
            "prediction_mode='mean_free_residual' is intended only for "
            "Cahn--Hilliard one-step evaluation datasets."
        )

    inputs = build_model_inputs(
        u_current=u_current,
        x=x,
        epsilons=epsilons,
        mobilities=mobilities,
        one_step_config=one_step_config,
    )

    expected_channels = getattr(model, "in_channels", None)
    if expected_channels is not None and inputs.shape[-1] != expected_channels:
        raise ValueError(
            f"Input channel mismatch: built {inputs.shape[-1]} channels, "
            f"but model expects {expected_channels}."
        )

    raw_predictions = predict_one_step_batches(
        model=model,
        inputs=inputs,
        batch_size=batch_size,
        device=device,
    )
    predictions = apply_prediction_mode_numpy(
        raw_predictions=raw_predictions,
        u_current=u_current,
        prediction_mode=prediction_mode,
    )

    rel_l2_values = relative_l2_per_sample(predictions, u_next)

    return {
        "equation": dataset.equation,
        "split": split,
        "checkpoint_path": checkpoint_path,
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "prediction_mode": prediction_mode,
        "n_trajectories": int(indices.size),
        "n_samples": int(u_next.shape[0]),
        "batch_size": int(batch_size),
        "mse": mse(predictions, u_next),
        "mean_relative_l2": float(np.mean(rel_l2_values)),
        "median_relative_l2": float(np.median(rel_l2_values)),
        "max_relative_l2": float(np.max(rel_l2_values)),
        "global_relative_l2": global_relative_l2(predictions, u_next),
        "one_step_include_x": bool(one_step_config.include_x),
        "one_step_include_epsilon": bool(one_step_config.include_epsilon),
        "one_step_include_mobility": bool(one_step_config.include_mobility),
    }


def save_json(path: str | Path, rows: list[dict[str, Any]]) -> None:
    """Save rows as JSON."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, sort_keys=True)


def save_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    """Save rows as CSV."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        raise ValueError("rows must be non-empty.")

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_results(rows: list[dict[str, Any]]) -> None:
    """Print evaluation results."""
    print()
    print("=" * 80)
    print("FNO one-step checkpoint evaluation")
    print("=" * 80)

    for row in rows:
        print()
        print(
            f"[{row['split']}] epoch={row['checkpoint_epoch']} "
            f"mode={row['prediction_mode']} "
            f"n_samples={row['n_samples']}"
        )
        print(f"  mse:              {row['mse']:.6e}")
        print(f"  mean relL2:       {row['mean_relative_l2']:.6e}")
        print(f"  global relL2:     {row['global_relative_l2']:.6e}")
        print(f"  median relL2:     {row['median_relative_l2']:.6e}")
        print(f"  max relL2:        {row['max_relative_l2']:.6e}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to a saved trajectory dataset .npz file.",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to FNO checkpoint, usually best_model.pt or last_model.pt.",
    )
    parser.add_argument(
        "--split",
        default="all_splits",
        choices=["train", "val", "test", "all", "all_splits"],
        help="Dataset split to evaluate.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device, e.g. 'auto', 'cpu', or 'cuda'.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Evaluation batch size.",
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
        help="Print the full split-level metric table.",
    )

    return parser.parse_args()


def main() -> None:
    """Run FNO one-step checkpoint evaluation."""
    args = parse_args()

    device = resolve_device(args.device)
    dataset = load_trajectory_dataset(args.dataset)
    model, checkpoint = load_fno_checkpoint(args.checkpoint, device=device)

    if args.split == "all_splits":
        splits = ["train", "val", "test"]
    else:
        splits = [args.split]

    print(f"Evaluating one-step checkpoint on {len(splits)} split(s)...")

    rows = [
        evaluate_checkpoint_on_split(
            dataset=dataset,
            model=model,
            checkpoint=checkpoint,
            checkpoint_path=args.checkpoint,
            split=split,
            batch_size=args.batch_size,
            device=device,
        )
        for split in splits
    ]

    if args.verbose:
        print_results(rows)

    if args.output_json is not None:
        save_json(args.output_json, rows)

    if args.output_csv is not None:
        save_csv(args.output_csv, rows)

    outputs = [path for path in (args.output_json, args.output_csv) if path]
    print(f"Completed one-step checkpoint evaluation: {len(rows)} result row(s).")
    if outputs:
        print(f"Outputs: {', '.join(outputs)}")


if __name__ == "__main__":
    main()
