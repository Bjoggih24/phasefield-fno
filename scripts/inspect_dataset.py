"""
Inspect a generated trajectory dataset.

Example
-------
python scripts/inspect_dataset.py \
    --dataset artifacts/datasets/allen_cahn/development/small.npz \
    --figures-dir report/figures/inspect_allen_cahn_small \
    --n-examples 3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from phaseops.data.generate import summarize_dataset
from phaseops.data.storage import load_trajectory_dataset
from phaseops.equations.parameters import PhaseFieldParams
from phaseops.grids import PeriodicGrid1D
from phaseops.plotting.trajectories import (
    save_energy_mass_plot,
    save_trajectory_heatmap,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Path to generated to .npz dataset.",
    )
    parser.add_argument(
        "--figures-dir",
        type=str,
        default=None,
        help="Optional directory where inspection figures should be saved.",
    )
    parser.add_argument(
        "--n-examples",
        type=int,
        default=3,
        help="Number of example trajectories to plot.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print metadata, array shapes, ranges, and split indices.",
    )

    return parser.parse_args()


def _format_indices(indices: np.ndarray) -> str:
    """Format split indices compactly for terminal output."""
    return "[" + ", ".join(str(int(i)) for i in indices) + "]"


def main() -> None:
    args = parse_args()

    dataset_path = Path(args.dataset)
    dataset = load_trajectory_dataset(dataset_path)

    summary = summarize_dataset(dataset)

    print(
        f"Dataset: {dataset_path} ({dataset.equation}; "
        f"trajectories={dataset.n_trajectories}, grid={dataset.n_grid}, "
        f"time={dataset.n_saved})"
    )
    print(
        "Splits: "
        f"train={len(dataset.splits.train)}, val={len(dataset.splits.val)}, "
        f"test={len(dataset.splits.test)}"
    )

    if args.verbose:
        print(json.dumps(summary, indent=2, sort_keys=True))
        print(f"trajectories: {dataset.trajectories.shape}")
        print(f"x: {dataset.x.shape}; t: {dataset.t.shape}")
        print(f"epsilons: {dataset.epsilons.shape}")
        print(f"mobilities: {dataset.mobilities.shape}")
        print(f"seeds: {dataset.seeds.shape}")
        print(f"train indices: {_format_indices(dataset.splits.train)}")
        print(f"val indices: {_format_indices(dataset.splits.val)}")
        print(f"test indices: {_format_indices(dataset.splits.test)}")
        if dataset.t.size > 1:
            dt_saved = np.diff(dataset.t)
            print(f"saved dt min/max: {dt_saved.min()} / {dt_saved.max()}")
        print(f"epsilon min/max: {dataset.epsilons.min()} / {dataset.epsilons.max()}")
        print(
            f"mobility min/max: {dataset.mobilities.min()} / "
            f"{dataset.mobilities.max()}"
        )

    if args.figures_dir is None:
        return

    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    grid = PeriodicGrid1D(
        n=int(dataset.metadata["grid"]["n"]),
        length=float(dataset.metadata["grid"]["length"]),
    )

    n_examples = min(args.n_examples, dataset.n_trajectories)

    for i in range(n_examples):
        params = PhaseFieldParams(
            epsilon=float(dataset.epsilons[i]),
            mobility=float(dataset.mobilities[i]),
        )

        title_prefix = (
            f"{dataset.equation}, trajectory {i}, " f"epsilon={dataset.epsilons[i]:.4g}"
        )

        save_trajectory_heatmap(
            u=dataset.trajectories[i],
            x=dataset.x,
            t=dataset.t,
            output_path=figures_dir / f"trajectory_{i:03d}_heatmap.png",
            title=f"{title_prefix}: field",
        )

        save_energy_mass_plot(
            u=dataset.trajectories[i],
            t=dataset.t,
            grid=grid,
            params=params,
            output_path=figures_dir / f"trajectory_{i:03d}_energy_mass.png",
            title=f"{title_prefix}: diagnostics",
        )

    print(f"Figures: {figures_dir}")


if __name__ == "__main__":
    main()
