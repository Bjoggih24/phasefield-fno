"""Short-rollout training utilities for FNO time-step models."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypeAlias

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from phaseops.config import load_yaml_mapping
from phaseops.data.rollout_datasets import (
    ShortRolloutDatasetConfig,
    make_short_rollout_dataloaders,
)
from phaseops.data.storage import load_trajectory_dataset
from phaseops.losses.supervised import relative_l2_error, weighted_supervised_loss
from phaseops.models.fno1d import FNO1D
from phaseops.training.supervised import (
    PredictionMode,
    apply_prediction_mode,
    build_fno_config,
    build_loss_weights,
    resolve_device,
    save_checkpoint,
    save_metrics_json,
    set_global_seed,
    validate_prediction_mode,
)

Tensor: TypeAlias = torch.Tensor
HistoryRow = dict[str, int | float]


@dataclass(frozen=True)
class ShortRolloutTrainingConfig:
    """Configuration for short-rollout FNO training."""

    dataset_path: str
    output_dir: str
    seed: int
    device: str

    batch_size: int
    n_epochs: int
    learning_rate: float
    weight_decay: float
    shuffle_train: bool
    num_workers: int
    prediction_mode: PredictionMode

    rollout_steps: int

    one_step: dict[str, Any]
    model: dict[str, Any]
    loss: dict[str, Any]

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if self.n_epochs <= 0:
            raise ValueError("n_epochs must be positive.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive.")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative.")
        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative.")
        if self.rollout_steps <= 0:
            raise ValueError("rollout_steps must be positive.")

        validate_prediction_mode(self.prediction_mode)
        build_loss_weights(self.loss)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ShortRolloutTrainingConfig:
        training = dict(raw.get("training", {}))
        rollout = dict(raw.get("rollout", {}))

        return cls(
            dataset_path=str(raw["dataset_path"]),
            output_dir=str(raw["output_dir"]),
            seed=int(raw.get("seed", 0)),
            device=str(raw.get("device", "auto")),
            batch_size=int(training.get("batch_size", 16)),
            n_epochs=int(training.get("n_epochs", 50)),
            learning_rate=float(training.get("learning_rate", 1e-3)),
            weight_decay=float(training.get("weight_decay", 0.0)),
            shuffle_train=bool(training.get("shuffle_train", True)),
            num_workers=int(training.get("num_workers", 0)),
            prediction_mode=validate_prediction_mode(
                str(training.get("prediction_mode", "residual"))
            ),
            rollout_steps=int(rollout.get("steps", 3)),
            one_step=dict(raw.get("one_step", {})),
            model=dict(raw.get("model", {})),
            loss=dict(raw.get("loss", {})),
        )


def load_short_rollout_training_config(
    path: str | Path,
) -> ShortRolloutTrainingConfig:
    """Load short-rollout training config from YAML."""
    return ShortRolloutTrainingConfig.from_dict(load_yaml_mapping(path))


def build_short_rollout_dataset_config(
    *,
    one_step: dict[str, Any],
    rollout_steps: int,
) -> ShortRolloutDatasetConfig:
    """Build short-rollout dataset config from raw config dictionaries."""
    return ShortRolloutDatasetConfig(
        rollout_steps=rollout_steps,
        include_x=bool(one_step.get("include_x", True)),
        include_epsilon=bool(one_step.get("include_epsilon", True)),
        include_mobility=bool(one_step.get("include_mobility", False)),
        dtype=torch.float32,
    )


def replace_current_state_channel(inputs: Tensor, next_state: Tensor) -> Tensor:
    """
    Replace the first channel of an input tensor by the predicted next state.

    This preserves auxiliary channels such as x, epsilon, and mobility while
    making the model autoregressive.
    """
    if inputs.ndim != 3:
        raise ValueError("inputs must have shape (batch, n_grid, channels).")
    if next_state.ndim != 3:
        raise ValueError("next_state must have shape (batch, n_grid, 1).")
    if inputs.shape[0] != next_state.shape[0] or inputs.shape[1] != next_state.shape[1]:
        raise ValueError("inputs and next_state must agree on batch and grid size.")
    if next_state.shape[-1] != 1:
        raise ValueError("next_state must have one channel.")
    if inputs.shape[-1] < 1:
        raise ValueError("inputs must have at least one channel.")

    if inputs.shape[-1] == 1:
        return next_state

    return torch.cat([next_state, inputs[..., 1:]], dim=-1)


def short_rollout_loss(
    *,
    model: nn.Module,
    inputs: Tensor,
    targets: Tensor,
    prediction_mode: PredictionMode,
    loss_weights: dict[str, float],
    pde_dt: float | None = None,
    grid_length: float | None = None,
    pde_equation: str = "allen_cahn",
) -> dict[str, Tensor]:
    """
    Unroll a model for K steps and return averaged loss components.

    inputs has shape (batch, n_grid, channels).
    targets has shape (batch, K, n_grid, 1).
    """
    if targets.ndim != 4:
        raise ValueError("targets must have shape (batch, rollout_steps, n_grid, 1).")
    if inputs.ndim != 3:
        raise ValueError("inputs must have shape (batch, n_grid, channels).")
    if inputs.shape[0] != targets.shape[0] or inputs.shape[1] != targets.shape[2]:
        raise ValueError("inputs and targets must agree on batch and grid size.")

    rollout_steps = targets.shape[1]
    if rollout_steps <= 0:
        raise ValueError("targets must contain at least one rollout step.")

    weights = build_loss_weights(loss_weights)

    current_inputs = inputs

    loss_sum = inputs.new_tensor(0.0)
    data_sum = inputs.new_tensor(0.0)
    mass_sum = inputs.new_tensor(0.0)
    gradient_sum = inputs.new_tensor(0.0)
    pde_sum = inputs.new_tensor(0.0)
    rel_l2_sum = inputs.new_tensor(0.0)

    predictions: list[Tensor] = []

    for step in range(rollout_steps):
        target_step = targets[:, step]

        raw_prediction = model(current_inputs)
        prediction = apply_prediction_mode(
            raw_output=raw_prediction,
            inputs=current_inputs,
            prediction_mode=prediction_mode,
        )

        losses = weighted_supervised_loss(
            prediction=prediction,
            target=target_step,
            inputs=current_inputs,
            data_weight=weights["data_weight"],
            mass_weight=weights["mass_weight"],
            gradient_weight=weights["gradient_weight"],
            pde_weight=weights["pde_weight"],
            pde_dt=pde_dt,
            grid_length=grid_length,
            pde_equation=pde_equation,
        )

        loss_sum = loss_sum + losses["loss"]
        data_sum = data_sum + losses["data_loss"]
        mass_sum = mass_sum + losses["mass_loss"]
        gradient_sum = gradient_sum + losses["gradient_loss"]
        pde_sum = pde_sum + losses["pde_loss"]
        rel_l2_sum = rel_l2_sum + relative_l2_error(prediction, target_step)

        predictions.append(prediction)
        current_inputs = replace_current_state_channel(current_inputs, prediction)

    scale = 1.0 / float(rollout_steps)

    return {
        "loss": loss_sum * scale,
        "data_loss": data_sum * scale,
        "mass_loss": mass_sum * scale,
        "gradient_loss": gradient_sum * scale,
        "pde_loss": pde_sum * scale,
        "relative_l2": rel_l2_sum * scale,
        "predictions": torch.stack(predictions, dim=1),
    }


def move_rollout_batch_to_device(
    batch: tuple[Tensor, Tensor],
    *,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Move one short-rollout batch to device."""
    inputs, targets = batch
    return inputs.to(device), targets.to(device)


def train_short_rollout_one_epoch(
    *,
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    prediction_mode: PredictionMode,
    loss_weights: dict[str, float],
    pde_dt: float | None = None,
    grid_length: float | None = None,
    pde_equation: str = "allen_cahn",
) -> dict[str, float]:
    """Train for one short-rollout epoch."""
    model.train()

    loss_sum = 0.0
    data_loss_sum = 0.0
    mass_loss_sum = 0.0
    gradient_loss_sum = 0.0
    pde_loss_sum = 0.0
    rel_l2_sum = 0.0
    n_samples = 0

    for batch in dataloader:
        inputs, targets = move_rollout_batch_to_device(batch, device=device)
        batch_size = inputs.shape[0]

        optimizer.zero_grad(set_to_none=True)

        losses = short_rollout_loss(
            model=model,
            inputs=inputs,
            targets=targets,
            prediction_mode=prediction_mode,
            loss_weights=loss_weights,
            pde_dt=pde_dt,
            grid_length=grid_length,
            pde_equation=pde_equation,
        )

        loss = losses["loss"]
        loss.backward()
        optimizer.step()

        loss_sum += float(loss.detach().cpu()) * batch_size
        data_loss_sum += float(losses["data_loss"].detach().cpu()) * batch_size
        mass_loss_sum += float(losses["mass_loss"].detach().cpu()) * batch_size
        gradient_loss_sum += float(losses["gradient_loss"].detach().cpu()) * batch_size
        pde_loss_sum += float(losses["pde_loss"].detach().cpu()) * batch_size
        rel_l2_sum += float(losses["relative_l2"].detach().cpu()) * batch_size
        n_samples += batch_size

    if n_samples == 0:
        raise ValueError("Training dataloader produced zero samples.")

    return {
        "loss": loss_sum / n_samples,
        "data_loss": data_loss_sum / n_samples,
        "mass_loss": mass_loss_sum / n_samples,
        "gradient_loss": gradient_loss_sum / n_samples,
        "pde_loss": pde_loss_sum / n_samples,
        "relative_l2": rel_l2_sum / n_samples,
    }


@torch.no_grad()
def evaluate_short_rollout(
    *,
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    prediction_mode: PredictionMode,
    loss_weights: dict[str, float],
    pde_dt: float | None = None,
    grid_length: float | None = None,
    pde_equation: str = "allen_cahn",
) -> dict[str, float]:
    """Evaluate short-rollout loss."""
    model.eval()

    loss_sum = 0.0
    data_loss_sum = 0.0
    mass_loss_sum = 0.0
    gradient_loss_sum = 0.0
    pde_loss_sum = 0.0
    rel_l2_sum = 0.0
    n_samples = 0

    for batch in dataloader:
        inputs, targets = move_rollout_batch_to_device(batch, device=device)
        batch_size = inputs.shape[0]

        losses = short_rollout_loss(
            model=model,
            inputs=inputs,
            targets=targets,
            prediction_mode=prediction_mode,
            loss_weights=loss_weights,
            pde_dt=pde_dt,
            grid_length=grid_length,
            pde_equation=pde_equation,
        )

        loss_sum += float(losses["loss"].detach().cpu()) * batch_size
        data_loss_sum += float(losses["data_loss"].detach().cpu()) * batch_size
        mass_loss_sum += float(losses["mass_loss"].detach().cpu()) * batch_size
        gradient_loss_sum += float(losses["gradient_loss"].detach().cpu()) * batch_size
        pde_loss_sum += float(losses["pde_loss"].detach().cpu()) * batch_size
        rel_l2_sum += float(losses["relative_l2"].detach().cpu()) * batch_size
        n_samples += batch_size

    if n_samples == 0:
        raise ValueError("Evaluation dataloader produced zero samples.")

    return {
        "loss": loss_sum / n_samples,
        "data_loss": data_loss_sum / n_samples,
        "mass_loss": mass_loss_sum / n_samples,
        "gradient_loss": gradient_loss_sum / n_samples,
        "pde_loss": pde_loss_sum / n_samples,
        "relative_l2": rel_l2_sum / n_samples,
    }


def save_history_csv(path: str | Path, history: list[HistoryRow]) -> None:
    """Save short-rollout training history as CSV."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not history:
        raise ValueError("history must be non-empty.")

    fieldnames = list(history[0].keys())

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def train_short_rollout_fno(
    config: ShortRolloutTrainingConfig,
    *,
    verbose: bool = True,
    reporter: Callable[[str], None] | None = None,
) -> tuple[FNO1D, list[HistoryRow]]:
    """Train an FNO using short autoregressive rollout loss."""
    set_global_seed(config.seed)

    device = resolve_device(config.device)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_trajectory_dataset(config.dataset_path)

    if dataset.equation != "allen_cahn":
        raise ValueError(
            "Short-rollout ablation is currently intended for Allen--Cahn."
        )

    if config.prediction_mode == "mean_free_residual":
        raise ValueError("mean_free_residual is intended for Cahn--Hilliard, not AC.")

    loss_weights = build_loss_weights(config.loss)

    rollout_config = build_short_rollout_dataset_config(
        one_step=config.one_step,
        rollout_steps=config.rollout_steps,
    )

    if loss_weights["pde_weight"] > 0.0:
        if not rollout_config.include_x or not rollout_config.include_epsilon:
            raise ValueError(
                "PDE residual loss assumes channels [u, x, epsilon], so include_x "
                "and include_epsilon must both be true."
            )

    train_loader, val_loader, test_loader = make_short_rollout_dataloaders(
        dataset,
        batch_size=config.batch_size,
        config=rollout_config,
        shuffle_train=config.shuffle_train,
        num_workers=config.num_workers,
    )

    train_dataset = train_loader.dataset
    in_channels = train_dataset.n_channels  # type: ignore[attr-defined]

    model_config = build_fno_config(config.model, in_channels=in_channels)
    model = FNO1D(model_config).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    pde_dt: float | None = None
    grid_length: float | None = None
    pde_equation = dataset.equation

    if loss_weights["pde_weight"] > 0.0:
        if dataset.t.size < 2:
            raise ValueError("Dataset must contain at least two saved times.")
        pde_dt = float(dataset.t[1] - dataset.t[0])
        grid_length = float(dataset.metadata["grid"]["length"])

    with (output_dir / "training_config_resolved.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(asdict(config), f, indent=2, sort_keys=True)

    history: list[HistoryRow] = []
    best_val_loss = float("inf")

    if verbose and reporter is not None:
        reporter(f"Device: {device}")
        reporter(f"Dataset: {config.dataset_path}")
        reporter(f"Output directory: {output_dir}")
        reporter(f"Input channels: {in_channels}")
        reporter(f"Prediction mode: {config.prediction_mode}")
        reporter(f"Rollout steps: {config.rollout_steps}")
        reporter(f"Loss weights: {loss_weights}")
        reporter(f"Train batches: {len(train_loader)}")
        reporter(f"Val batches: {len(val_loader)}")
        reporter(f"Test batches: {len(test_loader)}")

    for epoch in range(1, config.n_epochs + 1):
        train_metrics = train_short_rollout_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            prediction_mode=config.prediction_mode,
            loss_weights=loss_weights,
            pde_dt=pde_dt,
            grid_length=grid_length,
            pde_equation=pde_equation,
        )
        val_metrics = evaluate_short_rollout(
            model=model,
            dataloader=val_loader,
            device=device,
            prediction_mode=config.prediction_mode,
            loss_weights=loss_weights,
            pde_dt=pde_dt,
            grid_length=grid_length,
            pde_equation=pde_equation,
        )

        row: HistoryRow = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_data_loss": train_metrics["data_loss"],
            "train_mass_loss": train_metrics["mass_loss"],
            "train_gradient_loss": train_metrics["gradient_loss"],
            "train_pde_loss": train_metrics["pde_loss"],
            "train_relative_l2": train_metrics["relative_l2"],
            "val_loss": val_metrics["loss"],
            "val_data_loss": val_metrics["data_loss"],
            "val_mass_loss": val_metrics["mass_loss"],
            "val_gradient_loss": val_metrics["gradient_loss"],
            "val_pde_loss": val_metrics["pde_loss"],
            "val_relative_l2": val_metrics["relative_l2"],
        }
        history.append(row)

        if verbose and reporter is not None:
            reporter(
                f"Epoch {epoch:04d} | "
                f"train loss {train_metrics['loss']:.6e} | "
                f"train relL2 {train_metrics['relative_l2']:.6e} | "
                f"val loss {val_metrics['loss']:.6e} | "
                f"val relL2 {val_metrics['relative_l2']:.6e}"
            )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            save_checkpoint(
                output_dir / "best_model.pt",
                model=model,
                optimizer=optimizer,
                training_config=config,  # type: ignore[arg-type]
                epoch=epoch,
                metrics=val_metrics,
            )

    last_test_metrics = evaluate_short_rollout(
        model=model,
        dataloader=test_loader,
        device=device,
        prediction_mode=config.prediction_mode,
        loss_weights=loss_weights,
        pde_dt=pde_dt,
        grid_length=grid_length,
        pde_equation=pde_equation,
    )

    save_checkpoint(
        output_dir / "last_model.pt",
        model=model,
        optimizer=optimizer,
        training_config=config,  # type: ignore[arg-type]
        epoch=config.n_epochs,
        metrics=last_test_metrics,
    )

    best_checkpoint_path = output_dir / "best_model.pt"
    best_checkpoint = torch.load(
        best_checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    if "model_state_dict" not in best_checkpoint:
        raise ValueError("Best checkpoint is missing 'model_state_dict'.")

    model.load_state_dict(best_checkpoint["model_state_dict"])
    model.to(device)

    best_test_metrics = evaluate_short_rollout(
        model=model,
        dataloader=test_loader,
        device=device,
        prediction_mode=config.prediction_mode,
        loss_weights=loss_weights,
        pde_dt=pde_dt,
        grid_length=grid_length,
        pde_equation=pde_equation,
    )

    best_epoch = int(best_checkpoint.get("epoch", -1))

    if verbose and reporter is not None:
        reporter(
            "Best checkpoint short-rollout test metrics | "
            f"epoch {best_epoch:04d} | "
            f"loss {best_test_metrics['loss']:.6e} | "
            f"relL2 {best_test_metrics['relative_l2']:.6e}"
        )

    save_history_csv(output_dir / "history.csv", history)

    save_metrics_json(output_dir / "best_test_metrics.json", best_test_metrics)
    save_metrics_json(output_dir / "last_test_metrics.json", last_test_metrics)

    test_summary = {
        "selected_checkpoint": "best_model.pt",
        "best_checkpoint_epoch": best_epoch,
        "last_checkpoint_epoch": config.n_epochs,
        "best_test_metrics": best_test_metrics,
        "last_test_metrics": last_test_metrics,
        "rollout_steps": config.rollout_steps,
    }

    save_metrics_json(output_dir / "test_metrics_summary.json", test_summary)
    save_metrics_json(output_dir / "test_metrics.json", best_test_metrics)

    return model, history
