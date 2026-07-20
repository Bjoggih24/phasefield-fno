"""Utilities for the confirmatory Allen--Cahn support ladder."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from phaseops.analysis.support_geometry import (
    StandardizedFeatureGeometry,
)


@dataclass(frozen=True)
class RandomFourierDomain:
    """Rectangular random-Fourier generator domain."""

    min_mode: tuple[int, int]
    max_mode: tuple[int, int]
    spectral_decay: tuple[float, float]

    def __post_init__(self) -> None:
        for name, bounds in (
            ("min_mode", self.min_mode),
            ("max_mode", self.max_mode),
            (
                "spectral_decay",
                self.spectral_decay,
            ),
        ):
            if bounds[1] < bounds[0]:
                raise ValueError(
                    f"{name} upper bound must be greater "
                    "than or equal to its lower bound."
                )

        if self.min_mode[0] <= 0:
            raise ValueError("min_mode lower bound must be positive.")

        if self.max_mode[0] <= 0:
            raise ValueError("max_mode lower bound must be positive.")

        if self.spectral_decay[0] < 0.0:
            raise ValueError("spectral_decay must be nonnegative.")

    def contains_parameters(
        self,
        parameters: dict[str, Any],
    ) -> bool:
        """Return whether one parameter tuple belongs to the domain."""
        min_mode = int(parameters["min_mode"])

        max_mode = int(parameters["max_mode"])

        spectral_decay = float(parameters["spectral_decay"])

        return bool(
            self.min_mode[0] <= min_mode <= self.min_mode[1]
            and self.max_mode[0] <= max_mode <= self.max_mode[1]
            and self.spectral_decay[0] <= spectral_decay <= self.spectral_decay[1]
            and min_mode <= max_mode
        )

    def contains_domain(
        self,
        other: RandomFourierDomain,
    ) -> bool:
        """Return whether another rectangular domain is nested inside."""
        return bool(
            self.min_mode[0] <= other.min_mode[0]
            and other.min_mode[1] <= self.min_mode[1]
            and self.max_mode[0] <= other.max_mode[0]
            and other.max_mode[1] <= self.max_mode[1]
            and self.spectral_decay[0] <= other.spectral_decay[0]
            and other.spectral_decay[1] <= self.spectral_decay[1]
        )


@dataclass(frozen=True)
class FrozenSupportMetric:
    """Frozen primary support metric used by the support ladder."""

    candidate_key: str
    geometry: StandardizedFeatureGeometry
    high_frequency_cutoff: int
    k_neighbors: int


def load_frozen_support_metric(
    path: str | Path,
) -> FrozenSupportMetric:
    """Load and validate the frozen support-metric artifact."""
    input_path = Path(path)

    if not input_path.is_file():
        raise FileNotFoundError(f"Frozen metric artifact does not exist: {input_path}")

    specification = json.loads(input_path.read_text(encoding="utf-8"))

    if specification.get("status") != "frozen":
        raise ValueError("Metric specification must have status='frozen'.")

    primary = specification.get(
        "primary_metric",
        {},
    )

    candidate_key = str(
        primary.get(
            "candidate_key",
            "",
        )
    )

    if candidate_key != "reduced__family__raw_knn_mean":
        raise ValueError("Unexpected frozen primary metric.")

    if primary.get("normalization") != "none":
        raise ValueError("Support ladder requires the raw frozen distance.")

    geometry_raw = primary.get(
        "geometry",
        {},
    )

    if geometry_raw.get("refit_for_confirmatory_support_ladder"):
        raise ValueError("Frozen geometry may not be refitted.")

    feature_columns = tuple(str(value) for value in primary["feature_columns"])

    geometry_columns = tuple(
        str(value)
        for value in geometry_raw.get(
            "feature_columns",
            feature_columns,
        )
    )

    if geometry_columns != feature_columns:
        raise ValueError(
            "Frozen geometry columns do not match "
            "the primary metric feature columns."
        )

    geometry = StandardizedFeatureGeometry(
        name=str(geometry_raw["name"]),
        feature_columns=feature_columns,
        dropped_feature_columns=tuple(
            str(value)
            for value in geometry_raw.get(
                "dropped_feature_columns",
                (),
            )
        ),
        mean=np.asarray(
            geometry_raw["mean"],
            dtype=np.float64,
        ),
        scale=np.asarray(
            geometry_raw["scale"],
            dtype=np.float64,
        ),
        n_fit_rows=int(geometry_raw["n_fit_rows"]),
    )

    return FrozenSupportMetric(
        candidate_key=candidate_key,
        geometry=geometry,
        high_frequency_cutoff=int(primary["high_frequency_cutoff"]),
        k_neighbors=int(primary["k_neighbors"]),
    )
