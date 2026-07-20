"""Generate an Allen--Cahn or Cahn--Hilliard dataset from a YAML config."""

from __future__ import annotations

import argparse
from pathlib import Path

from phaseops.data.generate import (
    TrajectoryDataset,
    generate_trajectory_dataset,
    load_generation_config,
)
from phaseops.data.storage import save_trajectory_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Data-generation YAML config.")
    return parser.parse_args()


def generate_from_config(path: str | Path) -> TrajectoryDataset:
    """Generate and save a dataset using the existing typed configuration path."""
    config = load_generation_config(path)
    dataset = generate_trajectory_dataset(config)
    save_trajectory_dataset(config.output_path, dataset)
    return dataset


def main() -> None:
    args = parse_args()
    config = load_generation_config(args.config)
    dataset = generate_from_config(args.config)
    print(f"Equation: {config.equation}")
    print(f"Output: {config.output_path}")
    print(
        "Dimensions: "
        f"trajectories={dataset.n_trajectories}, "
        f"grid={dataset.n_grid}, time={dataset.n_saved}"
    )


if __name__ == "__main__":
    main()
