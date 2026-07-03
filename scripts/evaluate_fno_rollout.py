"""Evaluate a trained FNO checkpoint by autoregressive rollout."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from phaseops.data.datasets import SplitName
from phaseops.data.storage import load_trajectory_dataset
from phaseops.equations.energy import mass, max_energy_increase, phase_field_energy
from phaseops.equations.parameters import PhaseFieldParams
from phaseops.grids import PeriodicGrid1D
from phaseops.metrics.errors import (
    mse_over_time,
    relative_l2_error_over_time,
    summarize_rollout_errors,
)
from phaseops.plotting.rollouts import (
    save_energy_mass_comparison,
    save_rollout_error_curve,
    save_rollout_heatmaps,
)
from phaseops.training.checkpoints import load_fno_checkpoint
from phaseops.training.rollout import rollout_on_trajectory, select_trajectory_indices
from phaseops.training.supervised import (
    PredictionMode,
    build_one_step_config,
    resolve_device,
    validate_prediction_mode,
)


@dataclass(frozen=True)
class RolloutEvaluationConfig:
    """Configuration for rollout evaluation."""

    dataset_path: str
    checkpoint_path: str
    output_dir: str
    device: str
    split: SplitName
    n_examples: int
    max_plots: int
    one_step: dict[str, Any]
    prediction_mode: str
    mass_projection: bool

    def __post_init__(self) -> None:
        if self.n_examples <= 0:
            raise ValueError("n_examples must be positive.")
        if self.split not in {"train", "val", "test", "all"}:
            raise ValueError("split must be one of 'train', 'val', 'test', 'all'.")
        if self.prediction_mode not in {
            "auto", 
            "direct", 
            "residual",
            "mean_free_residual",
        }:
            raise ValueError(
                "prediction_mode must be 'auto', 'direct', 'residual', "
                "or 'mean_free_residual'. "
            )
        if self.max_plots < 0:
            raise ValueError("max_plots must be non-negative.")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RolloutEvaluationConfig:
        """Create config from YAML-loaded dictionary."""
        return cls(
            dataset_path=str(raw["dataset_path"]),
            checkpoint_path=str(raw["checkpoint_path"]),
            output_dir=str(raw["output_dir"]),
            device=str(raw.get("device", "auto")),
            split=str(raw.get("split", "test")),
            n_examples=int(raw.get("n_examples", 3)),
            max_plots=int(raw.get("max_plots", raw.get("n_examples, 3"))),
            one_step=dict(raw.get("one_step", {})),
            prediction_mode=str(raw.get("prediction_mode", "auto")),
            mass_projection=bool(raw.get("mass_projection", False)),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to rollout evaluation YAML config.",
    )
    return parser.parse_args()


def load_rollout_evaluation_config(path: str | Path) -> RolloutEvaluationConfig:
    """Load rollout evaluation config from YAML."""
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError("Evaluation config must contain a YAML mapping.")

    return RolloutEvaluationConfig.from_dict(raw)


def infer_prediction_mode_from_checkpoint(
    checkpoint: dict[str, Any],
    *,
    requested_mode: str,
) -> PredictionMode:
    """Resolve rollout prediction mode from config/checkpoint."""
    if requested_mode != "auto":
        return validate_prediction_mode(requested_mode)

    training_config = checkpoint.get("training_config", {})

    if isinstance(training_config, dict):
        if "prediction_mode" in training_config:
            return validate_prediction_mode(str(training_config["prediction_mode"]))

        nested_training = training_config.get("training", {})
        if isinstance(nested_training, dict) and "prediction_mode" in nested_training:
            return validate_prediction_mode(str(nested_training["prediction_mode"]))

    return "direct"


def _write_metrics_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    """Write per-trajectory metrics to CSV."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        raise ValueError("rows must be non-empty.")

    fieldnames = list(rows[0].keys())

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _summarize_metric_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Average scalar metrics across evaluated trajectories."""
    numeric_keys = [
        key
        for key, value in rows[0].items()
        if key != "trajectory_index" and isinstance(value, float)
    ]

    summary: dict[str, float] = {}

    for key in numeric_keys:
        values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        summary[f"{key}_mean"] = float(np.mean(values))
        summary[f"{key}_max"] = float(np.max(values))

    return summary


def _initial_condition_kind(dataset: Any, trajectory_index: int) -> str:
    """Return stored initial-condition kind for a trajectory if available."""
    trajectory_metadata = dataset.metadata.get("trajectory_metadata", [])

    if not isinstance(trajectory_metadata, list):
        return "unknown"

    for item in trajectory_metadata:
        if not isinstance(item, dict):
            continue

        if int(item.get("trajectory_index", -1)) != trajectory_index:
            continue

        ic_info = item.get("initial_condition", {})
        if not isinstance(ic_info, dict):
            return "unknown"

        return str(ic_info.get("kind", "unknown"))

    return "unknown"


def _persistence_rollout(reference: np.ndarray) -> np.ndarray:
    """
    Autoregressive persistence rollout.

    This corresponds to predicting u_{k+1} = u_k at every step, so the whole
    rollout remains equal to the initial state.
    """
    ref = np.asarray(reference, dtype=np.float64)

    if ref.ndim != 2:
        raise ValueError("reference must have shape (n_time, n_grid).")

    return np.repeat(ref[0:1], repeats=ref.shape[0], axis=0)


def _prefix_metrics(prefix: str, metrics: dict[str, float]) -> dict[str, float]:
    """Prefix scalar metric names."""
    return {f"{prefix}_{key}": float(value) for key, value in metrics.items()}


def main() -> None:
    args = parse_args()
    config = load_rollout_evaluation_config(args.config)

    device = resolve_device(config.device)
    output_dir = Path(config.output_dir)
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_trajectory_dataset(config.dataset_path)

    if config.mass_projection and dataset.equation != "cahn_hilliard":
        raise ValueError(
            "mass_projection=True is intended only for Cahn--Hilliard rollouts."
        )
    model, checkpoint = load_fno_checkpoint(config.checkpoint_path, device=device)
    
    prediction_mode = infer_prediction_mode_from_checkpoint(
        checkpoint,
        requested_mode=config.prediction_mode,
    )

    if prediction_mode == "mean_free_residual" and dataset.equation != "cahn_hilliard":
        raise ValueError(
            "prediction_mode='mean_free_residual' is intended only for "
            "Cahn--Hilliard rollout datasets."
        )

    one_step_config = build_one_step_config(config.one_step)

    indices = select_trajectory_indices(dataset, split=config.split)
    selected_indices = indices[: min(config.n_examples, indices.size)]

    if selected_indices.size == 0:
        raise ValueError(f"No trajectories available for split {config.split!r}.")

    grid = PeriodicGrid1D(
        n=int(dataset.metadata["grid"]["n"]),
        length=float(dataset.metadata["grid"]["length"]),
    )

    rows: list[dict[str, Any]] = []

    print(f"Device: {device}")
    print(f"Dataset: {config.dataset_path}")
    print(f"Prediction mode: {prediction_mode}")
    print(f"Mass projection: {config.mass_projection}")
    print(f"Checkpoint: {config.checkpoint_path}")
    print(f"Output directory: {output_dir}")
    print(f"Split: {config.split}")
    print(f"Evaluating trajectory indices: {[int(i) for i in selected_indices]}")

    for plot_index, trajectory_index in enumerate(selected_indices):
        result = rollout_on_trajectory(
            model=model,
            dataset=dataset,
            trajectory_index=int(trajectory_index),
            config=one_step_config,
            device=device,
            prediction_mode=prediction_mode,
            mass_projection=config.mass_projection,
        )

        params = PhaseFieldParams(epsilon=result.epsilon, mobility=result.mobility)

        rel_l2 = relative_l2_error_over_time(result.prediction, result.reference)
        mse = mse_over_time(result.prediction, result.reference)

        persistence_prediction = _persistence_rollout(result.reference)

        reference_energy = phase_field_energy(
            result.reference,
            grid=grid,
            params=params,
            axis=-1,
        )
        prediction_energy = phase_field_energy(
            result.prediction,
            grid=grid,
            params=params,
            axis=-1,
        )
        reference_mass = mass(result.reference, grid=grid, axis=-1)
        prediction_mass = mass(result.prediction, grid=grid, axis=-1)

        row: dict[str, Any] = {
            "trajectory_index": int(trajectory_index),
            "prediction_mode": prediction_mode,
            "mass_projection": bool(config.mass_projection),
            "ic_kind": _initial_condition_kind(dataset, int(trajectory_index)),
            "epsilon": float(result.epsilon),
            "mobility": float(result.mobility),
            **_prefix_metrics(
                "model",
                summarize_rollout_errors(result.prediction, result.reference),
            ),
            **_prefix_metrics(
                "persistence",
                summarize_rollout_errors(persistence_prediction, result.reference),
            ),
            "reference_energy_initial": float(reference_energy[0]),
            "reference_energy_final": float(reference_energy[-1]),
            "reference_max_energy_increase": max_energy_increase(reference_energy),
            "prediction_energy_initial": float(prediction_energy[0]),
            "prediction_energy_final": float(prediction_energy[-1]),
            "prediction_max_energy_increase": max_energy_increase(prediction_energy),
            "reference_mass_initial": float(reference_mass[0]),
            "reference_mass_final": float(reference_mass[-1]),
            "reference_max_abs_mass_drift": float(
                np.max(np.abs(reference_mass - reference_mass[0]))
            ),
            "prediction_mass_initial": float(prediction_mass[0]),
            "prediction_mass_final": float(prediction_mass[-1]),
            "prediction_max_abs_mass_drift": float(
                np.max(np.abs(prediction_mass - prediction_mass[0]))
            ),
        }

        rows.append(row)
        if plot_index < config.max_plots:
            prefix = f"trajectory_{int(trajectory_index):03d}"
            title = (
                f"{dataset.equation} trajectory {int(trajectory_index)}, "
                f"epsilon={result.epsilon:.4g}"
            )

            save_rollout_heatmaps(
                reference=result.reference,
                prediction=result.prediction,
                x=result.x,
                t=result.t,
                output_dir=figures_dir,
                prefix=prefix,
                title=title,
            )

            save_rollout_error_curve(
                t=result.t,
                relative_l2=rel_l2,
                mse=mse,
                output_path=figures_dir / f"{prefix}_error_curve.png",
                title=f"{title}: rollout error",
            )

            save_energy_mass_comparison(
                t=result.t,
                reference_energy=reference_energy,
                prediction_energy=prediction_energy,
                reference_mass=reference_mass,
                prediction_mass=prediction_mass,
                output_path=figures_dir / f"{prefix}_energy_mass.png",
                title=f"{title}: energy/mass",
            )

    metrics_csv_path = output_dir / "rollout_metrics.csv"
    _write_metrics_csv(metrics_csv_path, rows)

    summary = {
        "dataset_path": config.dataset_path,
        "checkpoint_path": config.checkpoint_path,
        "prediction_mode": prediction_mode,
        "mass_projection": bool(config.mass_projection),
        "split": config.split,
        "n_evaluated": int(len(rows)),
        "max_plots": int(config.max_plots),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        **_summarize_metric_rows(rows),
    }

    with (output_dir / "rollout_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    print("\n=== Rollout summary ===")
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"\nSaved rollout metrics to: {metrics_csv_path}")
    print(f"Saved figures to: {figures_dir}")


if __name__ == "__main__":
    main()
