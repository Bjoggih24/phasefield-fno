"""Train a supervised FNO model from a YAML config."""

from __future__ import annotations

import argparse

from phaseops.training.supervised import load_training_config, train_supervised_fno


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML training config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = load_training_config(args.config)
    train_supervised_fno(config, reporter=print)


if __name__ == "__main__":
    main()
