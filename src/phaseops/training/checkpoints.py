"""Checkpoint loading utilities for trained FNO models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from phaseops.models.fno1d import FNO1D, FNO1DConfig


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

    if "model_config" not in checkpoint:
        raise ValueError("Checkpoint is missing 'model_config'.")
    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint is missing 'model_state_dict'.")

    model_config = FNO1DConfig(**checkpoint["model_config"])
    model = FNO1D(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    if eval_mode:
        model.eval()

    return model, checkpoint
