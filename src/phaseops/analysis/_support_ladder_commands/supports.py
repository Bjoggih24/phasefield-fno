"""Audit matched Allen--Cahn formal support-level datasets."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from phaseops.analysis._support_ladder_commands import emit as _emit
from phaseops.data.generate import (
    TrajectoryDataset,
)
from phaseops.data.storage import (
    load_trajectory_dataset,
)
from phaseops.paths import DEFAULT_PATHS

SUPPORT_PATHS: dict[str, Path] = {
    "s0": DEFAULT_PATHS.artifacts_root
    / "datasets/allen_cahn/reported/mixture_large.npz",
    "s1": DEFAULT_PATHS.artifacts_root
    / "datasets/allen_cahn/support_ladder/support_s1.npz",
    "s2": DEFAULT_PATHS.artifacts_root
    / "datasets/allen_cahn/support_ladder/support_s2.npz",
    "s3": DEFAULT_PATHS.artifacts_root
    / "datasets/allen_cahn/support_ladder/support_s3.npz",
}


FOURIER_DOMAINS: dict[
    str,
    dict[str, tuple[float, float]],
] = {
    "s0": {
        "min_mode": (1, 4),
        "max_mode": (8, 18),
        "spectral_decay": (0.8, 2.0),
    },
    "s1": {
        "min_mode": (1, 6),
        "max_mode": (8, 22),
        "spectral_decay": (0.6, 2.0),
    },
    "s2": {
        "min_mode": (1, 10),
        "max_mode": (8, 30),
        "spectral_decay": (0.4, 2.0),
    },
    "s3": {
        "min_mode": (1, 16),
        "max_mode": (8, 36),
        "spectral_decay": (0.2, 2.0),
    },
}


OUTPUT_PATH = (
    DEFAULT_PATHS.results_root
    / "support_geometry/allen_cahn/support_ladder/geometry/support_level_audit.json"
)


def trajectory_metadata(
    dataset: TrajectoryDataset,
) -> list[dict[str, Any]]:
    metadata = dataset.metadata.get("trajectory_metadata")

    if not isinstance(
        metadata,
        list,
    ):
        raise ValueError("Dataset does not contain trajectory metadata.")

    if len(metadata) != dataset.n_trajectories:
        raise ValueError("Trajectory metadata length is inconsistent.")

    return metadata


def initial_condition_kinds(
    dataset: TrajectoryDataset,
) -> list[str]:
    return [
        str(item["initial_condition"]["kind"]) for item in trajectory_metadata(dataset)
    ]


def parameters_inside_domain(
    parameters: dict[str, Any],
    domain: dict[
        str,
        tuple[float, float],
    ],
) -> bool:
    for name, bounds in domain.items():
        value = float(parameters[name])

        if not (bounds[0] <= value <= bounds[1]):
            return False

    return int(parameters["min_mode"]) <= int(parameters["max_mode"])


def validate_nested_domains() -> None:
    levels = [
        "s0",
        "s1",
        "s2",
        "s3",
    ]

    for inner_name, outer_name in zip(
        levels[:-1],
        levels[1:],
        strict=True,
    ):
        inner = FOURIER_DOMAINS[inner_name]

        outer = FOURIER_DOMAINS[outer_name]

        for parameter_name in inner:
            inner_low, inner_high = inner[parameter_name]

            outer_low, outer_high = outer[parameter_name]

            if not (outer_low <= inner_low and inner_high <= outer_high):
                raise ValueError(
                    f"{inner_name} is not nested inside "
                    f"{outer_name} for {parameter_name}."
                )


def verify_matched_arrays(
    reference: TrajectoryDataset,
    candidate: TrajectoryDataset,
    *,
    candidate_name: str,
) -> None:
    if reference.trajectories.shape != candidate.trajectories.shape:
        raise ValueError(f"{candidate_name} has an inconsistent " "trajectory shape.")

    np.testing.assert_array_equal(
        reference.x,
        candidate.x,
    )

    np.testing.assert_array_equal(
        reference.t,
        candidate.t,
    )

    np.testing.assert_array_equal(
        reference.epsilons,
        candidate.epsilons,
    )

    np.testing.assert_array_equal(
        reference.mobilities,
        candidate.mobilities,
    )

    np.testing.assert_array_equal(
        reference.seeds,
        candidate.seeds,
    )

    np.testing.assert_array_equal(
        reference.splits.train,
        candidate.splits.train,
    )

    np.testing.assert_array_equal(
        reference.splits.val,
        candidate.splits.val,
    )

    np.testing.assert_array_equal(
        reference.splits.test,
        candidate.splits.test,
    )


def realized_fourier_ranges(
    dataset: TrajectoryDataset,
) -> dict[str, list[float]]:
    values: dict[
        str,
        list[float],
    ] = {
        "min_mode": [],
        "max_mode": [],
        "spectral_decay": [],
    }

    for item in trajectory_metadata(dataset):
        initial_condition = item["initial_condition"]

        if initial_condition["kind"] != "random_fourier":
            continue

        parameters = initial_condition["parameters"]

        for name in values:
            values[name].append(float(parameters[name]))

    return {
        name: [
            float(np.min(entries)),
            float(np.max(entries)),
        ]
        for name, entries in values.items()
    }


def main() -> None:
    validate_nested_domains()

    datasets = {
        name: load_trajectory_dataset(path) for name, path in SUPPORT_PATHS.items()
    }

    reference = datasets["s0"]

    reference_kinds = np.asarray(
        initial_condition_kinds(reference),
        dtype=object,
    )

    non_fourier_mask = reference_kinds != "random_fourier"

    summary: dict[str, Any] = {
        "analysis": "support_level_audit",
        "status": "complete",
        "support_levels": {},
    }

    for name, dataset in datasets.items():
        if not np.isfinite(dataset.trajectories).all():
            raise ValueError(f"{name} contains non-finite trajectory values.")

        kinds = np.asarray(
            initial_condition_kinds(dataset),
            dtype=object,
        )

        if not np.array_equal(
            kinds,
            reference_kinds,
        ):
            raise ValueError(
                f"{name} does not preserve the matched " "IC-family sequence."
            )

        verify_matched_arrays(
            reference,
            dataset,
            candidate_name=name,
        )

        metadata = trajectory_metadata(dataset)

        for item in metadata:
            initial_condition = item["initial_condition"]

            if initial_condition["kind"] != "random_fourier":
                continue

            if not parameters_inside_domain(
                initial_condition["parameters"],
                FOURIER_DOMAINS[name],
            ):
                raise ValueError(
                    f"{name} contains a random-Fourier "
                    "sample outside its declared domain."
                )

        non_fourier_max_difference = float(
            np.max(
                np.abs(
                    dataset.trajectories[non_fourier_mask]
                    - reference.trajectories[non_fourier_mask]
                )
            )
        )

        if non_fourier_max_difference > 1.0e-14:
            raise ValueError(
                f"{name} changed a non-random-Fourier "
                "trajectory; maximum difference is "
                f"{non_fourier_max_difference:.3e}."
            )

        family_counts = Counter(kinds.tolist())

        summary["support_levels"][name] = {
            "dataset_path": str(SUPPORT_PATHS[name]),
            "n_trajectories": (dataset.n_trajectories),
            "n_train": int(dataset.splits.train.size),
            "n_validation": int(dataset.splits.val.size),
            "n_test": int(dataset.splits.test.size),
            "family_counts": {
                str(key): int(value) for key, value in sorted(family_counts.items())
            },
            "declared_fourier_domain": {
                parameter_name: list(bounds)
                for parameter_name, bounds in FOURIER_DOMAINS[name].items()
            },
            "realized_fourier_ranges": (realized_fourier_ranges(dataset)),
            "non_fourier_max_abs_difference_vs_s0": (non_fourier_max_difference),
        }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    _emit()
    _emit("=" * 88)
    _emit("Allen--Cahn formal support-level " "structural audit passed")
    _emit("=" * 88)
    _emit(f"Support levels: {len(datasets)}")
    _emit("Matched trajectories per level: " f"{reference.n_trajectories}")
    _emit("Unchanged non-Fourier trajectories: " f"{int(np.sum(non_fourier_mask))}")
    _emit(f"Audit: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
