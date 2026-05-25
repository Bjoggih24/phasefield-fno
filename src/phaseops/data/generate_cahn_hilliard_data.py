"""Generate Cahn--Hilliard trajectory data from a YAML config."""

from __future__ import annotations

import argparse
import json

from phaseops.data.generate import (
    generate_trajectory_dataset,
    load_generation_config,
    summarize_dataset,
)
from phaseops.data.storage import save_trajectory_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML data generation config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = load_generation_config(args.config)

    if config.equation != "cahn_hilliard":
        raise ValueError(f"Expected equation='cahn_hilliard', got {config.equation!r}.")

    dataset = generate_trajectory_dataset(config)
    save_trajectory_dataset(config.output_path, dataset)

    summary = summarize_dataset(dataset)

    print(f"Saved dataset to: {config.output_path}")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
