"""Supervised training utilities for FNO time-step models."""

from __future__ import annotations

import csv
import json
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from phaseops.config import load_yaml_mapping
from phaseops.data.datasets import (
    OneStepDatasetConfig,
    make_dataloaders,
)
from phaseops.data.storage import load_trajectory_dataset
from phaseops.losses.supervised import relative_l2_error, weighted_supervised_loss
from phaseops.models.fno1d import FNO1D, FNO1DConfig

Tensor: TypeAlias = torch.Tensor
HistoryRow = dict[str, int | float]
PredictionMode = Literal["direct", "residual", "mean_free_residual"]


@dataclass(frozen=True)
class SupervisedFNOTrainingConfig:
    """Configuration for supervised FNO training."""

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

    one_step: dict[str, Any]
    model: dict[str, Any]
    loss: dict[str, Any]

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if self.n_epochs <= 0:
            raise ValueError("n_epochs must be positive.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative.")
        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative.")
        validate_prediction_mode(self.prediction_mode)
        build_loss_weights(self.loss)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SupervisedFNOTrainingConfig:
        """Create a training config from a YAML-loaded dictionary."""
        training = dict(raw.get("training", {}))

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
            one_step=dict(raw.get("one_step", {})),
            model=dict(raw.get("model", {})),
            loss=dict(raw.get("loss", {})),
            prediction_mode=validate_prediction_mode(
                str(training.get("prediction_mode", "direct"))
            ),
        )


def load_training_config(path: str | Path) -> SupervisedFNOTrainingConfig:
    """Load supervised training config from YAML."""
    return SupervisedFNOTrainingConfig.from_dict(load_yaml_mapping(path))


def set_global_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> torch.device:
    """Resolve device string into a PyTorch device."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    requested = torch.device(device)

    if requested.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available.")

    return requested


def validate_prediction_mode(mode: str) -> PredictionMode:
    """Validate and normalize prediction mode."""
    if mode == "direct":
        return "direct"
    if mode == "residual":
        return "residual"
    if mode == "mean_free_residual":
        return "mean_free_residual"

    raise ValueError(
        "prediction_mode must be one of "
        "'direct', 'residual', or 'mean_free_residual'."
    )


def build_loss_weights(raw: dict[str, Any] | None = None) -> dict[str, float]:
    """Build and validate supervised loss weights from config."""
    raw = raw or {}

    data_weight = float(raw.get("data_weight", 1.0))
    mass_weight = float(raw.get("mass_weight", 0.0))
    gradient_weight = float(raw.get("gradient_weight", 0.0))
    pde_weight = float(raw.get("pde_weight", 0.0))

    if data_weight < 0.0:
        raise ValueError("loss.data_weight must be non-negative.")
    if mass_weight < 0.0:
        raise ValueError("loss.mass_weight must be non-negative.")
    if gradient_weight < 0.0:
        raise ValueError("loss.gradient_weight must be non-negative.")
    if pde_weight < 0.0:
        raise ValueError("loss.pde_weight must be non-negative.")
    if (
        data_weight == 0.0
        and mass_weight == 0.0
        and gradient_weight == 0.0
        and pde_weight == 0.0
    ):
        raise ValueError("At least one loss weight must be positive.")

    return {
        "data_weight": data_weight,
        "mass_weight": mass_weight,
        "gradient_weight": gradient_weight,
        "pde_weight": pde_weight,
    }


def mean_free_update(raw_output: Tensor) -> Tensor:
    """
    Project a predicted update to have zero spatial mean.

    This is used for conservative residual prediction. If

        delta_u = raw_output - mean_x(raw_output),

    then the residual update

        u_{k+1} = u_k + delta_u

    preserves the spatial mean of u_k exactly up to floating-point precision.
    """
    if raw_output.ndim != 3:
        raise ValueError("raw_output must have shape (batch, n_grid, out_channels).")

    return raw_output - raw_output.mean(dim=1, keepdim=True)


def apply_prediction_mode(
    *,
    raw_output: Tensor,
    inputs: Tensor,
    prediction_mode: PredictionMode,
) -> Tensor:
    """
    Convert raw model output into next-state prediction.

    In direct mode, the model directly predicts u_{k+1}.

    In residual mode, the model predicts a correction delta_u, and the
    next-state prediction is u_k + delta_u. The current state u_k is assumed
    to be the first input channel.

    In mean_free_residual mode, the model predicts a correction delta_u, but
    the correction is projected to have zero spatial mean before being added
    to u_k. This hard-codes one-step mean conservation and is intended for
    Cahn--Hilliard.
    """
    if raw_output.ndim != 3:
        raise ValueError("raw_output must have shape (batch, n_grid, out_channels).")
    if inputs.ndim != 3:
        raise ValueError("inputs must have shape (batch, n_grid, in_channels).")
    if raw_output.shape[0] != inputs.shape[0] or raw_output.shape[1] != inputs.shape[1]:
        raise ValueError(
            "raw_output and inputs must agree on batch and grid dimensions."
        )

    if prediction_mode == "direct":
        return raw_output

    if prediction_mode in {"residual", "mean_free_residual"}:
        current_state = inputs[..., 0:1]
        if current_state.shape != raw_output.shape:
            raise ValueError(
                "Residual modes require raw_output shape to match current-state shape."
            )

        update = raw_output
        if prediction_mode == "mean_free_residual":
            update = mean_free_update(update)

        return current_state + update

    raise ValueError(f"Unknown prediction_mode {prediction_mode!r}.")


def build_one_step_config(raw: dict[str, Any]) -> OneStepDatasetConfig:
    """Build one-step dataset config from a dictionary."""
    return OneStepDatasetConfig(
        include_x=bool(raw.get("include_x", True)),
        include_epsilon=bool(raw.get("include_epsilon", True)),
        include_mobility=bool(raw.get("include_mobility", False)),
        dtype=torch.float32,
    )


def build_fno_config(raw: dict[str, Any], *, in_channels: int) -> FNO1DConfig:
    """Build FNO config from a dictionary."""
    return FNO1DConfig(
        in_channels=in_channels,
        out_channels=int(raw.get("out_channels", 1)),
        modes=int(raw.get("modes", 16)),
        width=int(raw.get("width", 64)),
        n_layers=int(raw.get("n_layers", 4)),
        projection_hidden_channels=int(raw.get("projection_hidden_channels", 128)),
        activation=str(raw.get("activation", "gelu")),  # type: ignore[arg-type]
    )


def move_batch_to_device(
    batch: tuple[Tensor, Tensor],
    *,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Move one input-target batch to a device."""
    inputs, targets = batch
    return inputs.to(device), targets.to(device)


def train_one_epoch(
    *,
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    prediction_mode: PredictionMode = "direct",
    loss_weights: dict[str, float] | None = None,
    pde_dt: float | None = None,
    grid_length: float | None = None,
    pde_equation: str = "allen_cahn",
) -> dict[str, float]:
    """Train for one epoch and return averaged metrics."""
    model.train()

    weights = build_loss_weights(loss_weights)

    loss_sum = 0.0
    data_loss_sum = 0.0
    mass_loss_sum = 0.0
    gradient_loss_sum = 0.0
    pde_loss_sum = 0.0
    rel_l2_sum = 0.0
    n_samples = 0

    for batch in dataloader:
        inputs, targets = move_batch_to_device(batch, device=device)
        batch_size = inputs.shape[0]

        optimizer.zero_grad(set_to_none=True)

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
            data_weight=weights["data_weight"],
            mass_weight=weights["mass_weight"],
            gradient_weight=weights["gradient_weight"],
            pde_weight=weights["pde_weight"],
            pde_dt=pde_dt,
            grid_length=grid_length,
            pde_equation=pde_equation,
        )

        loss = losses["loss"]
        rel_l2 = relative_l2_error(predictions, targets)

        loss.backward()
        optimizer.step()

        loss_sum += float(loss.detach().cpu()) * batch_size
        data_loss_sum += float(losses["data_loss"].detach().cpu()) * batch_size
        mass_loss_sum += float(losses["mass_loss"].detach().cpu()) * batch_size
        gradient_loss_sum += float(losses["gradient_loss"].detach().cpu()) * batch_size
        pde_loss_sum += float(losses["pde_loss"].detach().cpu()) * batch_size
        rel_l2_sum += float(rel_l2.detach().cpu()) * batch_size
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
def evaluate_supervised(
    *,
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    prediction_mode: PredictionMode = "direct",
    loss_weights: dict[str, float] | None = None,
    pde_dt: float | None = None,
    grid_length: float | None = None,
    pde_equation: str = "allen_cahn",
) -> dict[str, float]:
    """Evaluate a supervised model and return averaged metrics."""
    model.eval()

    weights = build_loss_weights(loss_weights)

    loss_sum = 0.0
    data_loss_sum = 0.0
    mass_loss_sum = 0.0
    gradient_loss_sum = 0.0
    pde_loss_sum = 0.0
    rel_l2_sum = 0.0
    n_samples = 0

    for batch in dataloader:
        inputs, targets = move_batch_to_device(batch, device=device)
        batch_size = inputs.shape[0]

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
            data_weight=weights["data_weight"],
            mass_weight=weights["mass_weight"],
            gradient_weight=weights["gradient_weight"],
            pde_weight=weights["pde_weight"],
            pde_dt=pde_dt,
            grid_length=grid_length,
            pde_equation=pde_equation,
        )

        rel_l2 = relative_l2_error(predictions, targets)

        loss_sum += float(losses["loss"].detach().cpu()) * batch_size
        data_loss_sum += float(losses["data_loss"].detach().cpu()) * batch_size
        mass_loss_sum += float(losses["mass_loss"].detach().cpu()) * batch_size
        gradient_loss_sum += float(losses["gradient_loss"].detach().cpu()) * batch_size
        pde_loss_sum += float(losses["pde_loss"].detach().cpu()) * batch_size
        rel_l2_sum += float(rel_l2.detach().cpu()) * batch_size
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
    """Save training history as CSV."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not history:
        raise ValueError("history must be non-empty.")

    fieldnames = list(history[0].keys())

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def save_checkpoint(
    path: str | Path,
    *,
    model: FNO1D,
    optimizer: torch.optim.Optimizer,
    training_config: SupervisedFNOTrainingConfig,
    epoch: int,
    metrics: dict[str, float],
) -> None:
    """Save a model checkpoint."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "metrics": metrics,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_config": asdict(model.config),
        "training_config": asdict(training_config),
    }

    torch.save(checkpoint, output_path)


def save_metrics_json(path: str | Path, metrics: dict[str, Any]) -> None:
    """Save metrics as JSON."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)


def train_supervised_fno(
    config: SupervisedFNOTrainingConfig,
    *,
    verbose: bool = True,
    reporter: Callable[[str], None] | None = None,
) -> tuple[FNO1D, list[HistoryRow]]:
    """Train a supervised FNO model from a training config."""
    set_global_seed(config.seed)

    device = resolve_device(config.device)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_trajectory_dataset(config.dataset_path)

    if (
        config.prediction_mode == "mean_free_residual"
        and dataset.equation != "cahn_hilliard"
    ):
        raise ValueError(
            "prediction_mode='mean_free_residual' is intended only for "
            "Cahn--Hilliard training datasets."
        )

    one_step_config = build_one_step_config(config.one_step)

    loss_weights = build_loss_weights(config.loss)

    if loss_weights["pde_weight"] > 0.0:
        if not one_step_config.include_x or not one_step_config.include_epsilon:
            raise ValueError(
                "Allen--Cahn PDE residual loss currently assumes one-step inputs "
                "contain channels [u, x, epsilon], so include_x and "
                "include_epsilon must both be true."
            )

    train_loader, val_loader, test_loader = make_dataloaders(
        dataset,
        batch_size=config.batch_size,
        config=one_step_config,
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
        if dataset.equation != "allen_cahn":
            raise ValueError(
                "loss.pde_weight > 0 is currently supported "
                "only for Allen--Cahn datasets."
            )
        if dataset.t.size < 2:
            raise ValueError(
                "Dataset must contain at least two saved times " "for PDE loss."
            )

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
        reporter(f"Loss weights: {loss_weights}")
        reporter(f"Train batches: {len(train_loader)}")
        reporter(f"Val batches: {len(val_loader)}")
        reporter(f"Test batches: {len(test_loader)}")
        if loss_weights["pde_weight"] > 0.0:
            reporter(f"PDE residual dt: {pde_dt}")
            reporter(f"PDE residual grid length: {grid_length}")

    for epoch in range(1, config.n_epochs + 1):
        train_metrics = train_one_epoch(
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
        val_metrics = evaluate_supervised(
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
                f"train data {train_metrics['data_loss']:.6e} | "
                f"train mass {train_metrics['mass_loss']:.6e} | "
                f"train grad {train_metrics['gradient_loss']:.6e} | "
                f"train pde {train_metrics['pde_loss']:.6e} | "
                f"train relL2 {train_metrics['relative_l2']:.6e} | "
                f"val loss {val_metrics['loss']:.6e} | "
                f"val data {val_metrics['data_loss']:.6e} | "
                f"val mass {val_metrics['mass_loss']:.6e} | "
                f"val grad {val_metrics['gradient_loss']:.6e} | "
                f"val pde {val_metrics['pde_loss']:.6e} | "
                f"val relL2 {val_metrics['relative_l2']:.6e}"
            )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            save_checkpoint(
                output_dir / "best_model.pt",
                model=model,
                optimizer=optimizer,
                training_config=config,
                epoch=epoch,
                metrics=val_metrics,
            )

    last_test_metrics = evaluate_supervised(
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
        training_config=config,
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

    best_test_metrics = evaluate_supervised(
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
            "Best checkpoint test metrics | "
            f"epoch {best_epoch:04d} | "
            f"loss {best_test_metrics['loss']:.6e} | "
            f"relL2 {best_test_metrics['relative_l2']:.6e}"
        )
        reporter(
            "Last checkpoint test metrics | "
            f"epoch {config.n_epochs:04d} | "
            f"loss {last_test_metrics['loss']:.6e} | "
            f"relL2 {last_test_metrics['relative_l2']:.6e}"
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
    }

    save_metrics_json(output_dir / "test_metrics_summary.json", test_summary)

    # Backwards-compatible name. From now on this refers to the selected
    # checkpoint, i.e. the best validation checkpoint.
    save_metrics_json(output_dir / "test_metrics.json", best_test_metrics)

    return model, history
