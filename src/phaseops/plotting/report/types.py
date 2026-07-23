"""Small typed containers shared by report-asset builders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from numpy.typing import NDArray


@dataclass(frozen=True)
class FigureBuild:
    """One rendered figure and the provenance needed for its manifest."""

    figure_id: str
    figure: Any
    sources: tuple[Path, ...]
    selectors: dict[str, Any]
    aggregation: str
    uncertainty: str
    scale: str
    variant: str = "selected"
    warnings: tuple[str, ...] = ()
    qualifications: tuple[str, ...] = ()


@dataclass(frozen=True)
class SeedComparison:
    """Validated seed-level and stored summary data."""

    by_seed: pd.DataFrame
    mean_std: pd.DataFrame
    source_paths: tuple[Path, ...]


@dataclass(frozen=True)
class SupportMatrices:
    """The three frozen support-by-shell error matrices."""

    final: pd.DataFrame
    time_mean: pd.DataFrame
    maximum: pd.DataFrame
    source_paths: tuple[Path, ...]


@dataclass(frozen=True)
class ReliabilityInputs:
    """Frozen per-trajectory support data and breakpoint synthesis."""

    trajectories: pd.DataFrame
    synthesis: pd.DataFrame
    source_paths: tuple[Path, ...]


@dataclass(frozen=True)
class RolloutBundle:
    """One deterministic report-only model rollout."""

    arrays: dict[str, NDArray[Any]]
    metadata: dict[str, Any]
    npz_path: Path
    json_path: Path


@dataclass(frozen=True)
class F1Inputs:
    """Validated F1 rollout, context, and IC-feature sources."""

    bundle: RolloutBundle
    context: pd.DataFrame
    feature: pd.Series
    source_paths: tuple[Path, ...]
