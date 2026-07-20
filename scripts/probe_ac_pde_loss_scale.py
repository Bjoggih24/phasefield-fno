"""Probe Allen--Cahn PDE residual loss scale for a trained checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from phaseops.data.datasets import make_dataloaders
from phaseops.data.storage import load_trajectory_dataset
from phaseops.losses.supervised import relative_l2_error, weighted_supervised_loss
from phaseops.training.checkpoints import load_fno_checkpoint
from phaseops.training.supervised import (
    apply_prediction_mode,
    build_one_step_config,
    move_batch_to_device,
    resolve_device,
    validate_prediction_mode,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=str)
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--batch-size", default=32, type=int)
    parser.add_argument("--max-batches", default=20, type=int)
    parser.add_argument("--device", default="auto", type=str)
    parser.add_argument("--output-json", required=True, type=str)
    return parser.parse_args()


def infer_one_step_config_raw(checkpoint: dict[str, Any]) -> dict[str, Any]:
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


def infer_prediction_mode(checkpoint: dict[str, Any]) -> str:
    training_config = checkpoint.get("training_config", {})

    if isinstance(training_config, dict):
        if "prediction_mode" in training_config:
            return validate_prediction_mode(str(training_config["prediction_mode"]))

        nested_training = training_config.get("training", {})
        if isinstance(nested_training, dict) and "prediction_mode" in nested_training:
            return validate_prediction_mode(str(nested_training["prediction_mode"]))

    return "direct"


def _mean(values: list[float]) -> float:
    if not values:
        return float("nan")
    return float(np.mean(np.asarray(values, dtype=np.float64)))


@torch.no_grad()
def main() -> None:
    args = parse_args()

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if args.max_batches <= 0:
        raise ValueError("--max-batches must be positive.")

    device = resolve_device(args.device)

    dataset = load_trajectory_dataset(args.dataset)
    if dataset.equation != "allen_cahn":
        raise ValueError("This probe is for Allen--Cahn datasets only.")
    if dataset.t.size < 2:
        raise ValueError("Dataset must have at least two saved times.")

    pde_dt = float(dataset.t[1] - dataset.t[0])
    grid_length = float(dataset.metadata["grid"]["length"])

    model, checkpoint = load_fno_checkpoint(args.checkpoint, device=device)
    prediction_mode = infer_prediction_mode(checkpoint)
    one_step_config = build_one_step_config(infer_one_step_config_raw(checkpoint))

    train_loader, val_loader, test_loader = make_dataloaders(
        dataset,
        batch_size=args.batch_size,
        config=one_step_config,
        shuffle_train=False,
        num_workers=0,
    )

    loaders = {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
    }
    dataloader = loaders[args.split]

    rows: list[dict[str, float]] = []

    for batch_idx, batch in enumerate(dataloader):
        if batch_idx >= args.max_batches:
            break

        inputs, targets = move_batch_to_device(batch, device=device)

        raw_predictions = model(inputs)
        predictions = apply_prediction_mode(
            raw_output=raw_predictions,
            inputs=inputs,
            prediction_mode=prediction_mode,
        )

        losses = weighted_supervised_loss(
            prediction=predictions,
            target=targets,
            inputs=inputs,
            data_weight=1.0,
            mass_weight=0.0,
            gradient_weight=0.0,
            pde_weight=1.0,
            pde_dt=pde_dt,
            grid_length=grid_length,
            pde_equation="allen_cahn",
        )

        rel_l2 = relative_l2_error(predictions, targets)

        rows.append(
            {
                "data_loss": float(losses["data_loss"].detach().cpu()),
                "mass_loss": float(losses["mass_loss"].detach().cpu()),
                "gradient_loss": float(losses["gradient_loss"].detach().cpu()),
                "pde_loss": float(losses["pde_loss"].detach().cpu()),
                "relative_l2": float(rel_l2.detach().cpu()),
            }
        )

    if not rows:
        raise ValueError("No batches were evaluated.")

    summary = {
        "dataset": args.dataset,
        "checkpoint": args.checkpoint,
        "split": args.split,
        "batch_size": args.batch_size,
        "n_batches": len(rows),
        "prediction_mode": prediction_mode,
        "pde_dt": pde_dt,
        "grid_length": grid_length,
        "mean_data_loss": _mean([row["data_loss"] for row in rows]),
        "mean_mass_loss": _mean([row["mass_loss"] for row in rows]),
        "mean_gradient_loss": _mean([row["gradient_loss"] for row in rows]),
        "mean_pde_loss": _mean([row["pde_loss"] for row in rows]),
        "mean_relative_l2": _mean([row["relative_l2"] for row in rows]),
    }

    data = summary["mean_data_loss"]
    pde = summary["mean_pde_loss"]

    if np.isfinite(data) and np.isfinite(pde) and pde > 0.0:
        matching_lambda = data / pde
        summary["lambda_for_0p01_data_scale"] = 0.01 * matching_lambda
        summary["lambda_for_0p1_data_scale"] = 0.1 * matching_lambda
        summary["lambda_for_1p0_data_scale"] = matching_lambda
    else:
        summary["lambda_for_0p01_data_scale"] = None
        summary["lambda_for_0p1_data_scale"] = None
        summary["lambda_for_1p0_data_scale"] = None

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    print(f"Completed Allen--Cahn PDE-loss-scale probe: {len(rows)} batches.")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
