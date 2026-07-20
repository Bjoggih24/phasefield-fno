"""Checkpoint loading utilities for trained FNO models."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import torch

from phaseops.models.fno1d import FNO1D, FNO1DConfig

DEFAULT_ONE_STEP_CONFIG: Mapping[str, Any] = MappingProxyType(
    {
        "include_x": True,
        "include_epsilon": True,
        "include_mobility": False,
    }
)
PREDICTION_MODES = {"direct", "residual", "mean_free_residual"}


@dataclass(frozen=True)
class CheckpointMetadata:
    """Normalized model and training metadata from current or legacy checkpoints."""

    prediction_mode: str
    one_step: Mapping[str, Any]
    model: Mapping[str, Any]
    equation: str | None


def _mapping(value: object) -> dict[str, Any] | None:
    if isinstance(value, Mapping):
        return dict(value)
    return None


def _validated_prediction_mode(value: object) -> str:
    mode = str(value)
    if mode not in PREDICTION_MODES:
        raise ValueError(
            "prediction_mode must be 'direct', 'residual', or " "'mean_free_residual'."
        )
    return mode


def checkpoint_metadata(checkpoint: Mapping[str, Any]) -> CheckpointMetadata:
    """Normalize checkpoint metadata while preserving historical fallback order."""
    training = _mapping(checkpoint.get("training_config", {}))

    prediction_mode = "direct"
    if training is not None:
        if "prediction_mode" in training:
            prediction_mode = _validated_prediction_mode(training["prediction_mode"])
        else:
            nested_training = _mapping(training.get("training"))
            if nested_training is not None and "prediction_mode" in nested_training:
                prediction_mode = _validated_prediction_mode(
                    nested_training["prediction_mode"]
                )

    if training is None:
        one_step = dict(DEFAULT_ONE_STEP_CONFIG)
    else:
        one_step_value = training.get("one_step", {})
        one_step = _mapping(one_step_value)
        if one_step is None:
            one_step = dict(DEFAULT_ONE_STEP_CONFIG)

    model: dict[str, Any] = {}
    for value in (
        checkpoint.get("model_config"),
        training.get("model_config") if training is not None else None,
        training.get("model") if training is not None else None,
        checkpoint.get("model"),
    ):
        candidate = _mapping(value)
        if candidate is not None:
            model = candidate
            break

    equation: str | None = None
    for value in (
        checkpoint.get("equation"),
        training.get("equation") if training is not None else None,
    ):
        if isinstance(value, str):
            equation = value
            break

    return CheckpointMetadata(
        prediction_mode=prediction_mode,
        one_step=MappingProxyType(one_step),
        model=MappingProxyType(model),
        equation=equation,
    )


def resolve_checkpoint_prediction_mode(
    checkpoint: Mapping[str, Any],
    *,
    requested_mode: str = "auto",
) -> str:
    """Resolve an optional explicit mode before checkpoint metadata fallback."""
    if requested_mode != "auto":
        return _validated_prediction_mode(requested_mode)
    return checkpoint_metadata(checkpoint).prediction_mode


def load_fno_checkpoint(
    path: str | Path,
    *,
    device: torch.device,
    eval_mode: bool = True,
) -> tuple[FNO1D, dict[str, Any]]:
    """
    Load an FNO model from a training checkpoint.

    Parameters
    ----------
    path:
        Path to a ``best_model.pt`` or ``last_model.pt`` checkpoint.
    device:
        PyTorch device to load the model onto.
    eval_mode:
        If True, put the model in evaluation mode after loading.

    Returns
    -------
    tuple
        ``(model, checkpoint_dict)``.
    """
    checkpoint_path = Path(path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    metadata = checkpoint_metadata(checkpoint)
    if not metadata.model:
        raise ValueError("Checkpoint is missing 'model_config'.")
    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint is missing 'model_state_dict'.")

    model_config = FNO1DConfig(**metadata.model)
    model = FNO1D(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    if eval_mode:
        model.eval()

    return model, checkpoint
