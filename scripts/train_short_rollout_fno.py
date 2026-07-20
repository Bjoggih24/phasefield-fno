"""Train a short-rollout FNO from a YAML config."""

from __future__ import annotations

import argparse

from phaseops.training.short_rollout import (
    load_short_rollout_training_config,
    train_short_rollout_fno,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to YAML training config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_short_rollout_training_config(args.config)
    train_short_rollout_fno(config, reporter=print)


if __name__ == "__main__":
    main()
