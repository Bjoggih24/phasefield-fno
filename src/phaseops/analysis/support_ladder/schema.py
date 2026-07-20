"""Shared immutable schema for the Allen--Cahn support-ladder analysis."""

from __future__ import annotations

from types import MappingProxyType

SUPPORT_LEVELS: tuple[str, ...] = ("s0", "s1", "s2", "s3")
SHELLS: tuple[str, ...] = ("a0", "a1", "a2", "a3", "a4")
TARGET_COLUMNS = MappingProxyType(
    {
        "final_error": "model_relative_l2_final_seed_mean",
        "time_mean_error": "model_relative_l2_mean_seed_mean",
        "max_over_time_error": "model_relative_l2_max_seed_mean",
    }
)
DISTANCE_COLUMN = "support_distance_knn_mean"
MODEL_SEEDS: tuple[int, ...] = (5101, 5102, 5103)
FROZEN_FEATURE_COLUMNS: tuple[str, ...] = (
    "hf_ratio",
    "gradient_l2",
    "spectral_k95",
    "max_abs",
    "mean",
)
