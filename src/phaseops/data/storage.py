"""Storage utilities for trajectory datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from phaseops.data.generate import TrajectoryDataset
from phaseops.data.splits import SplitIndices


def save_trajectory_dataset(path: str | Path, dataset: TrajectoryDataset) -> None:
    """Save a trajectory dataset as a compressed ``.npz`` file."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metadata_json = json.dumps(dataset.metadata, indent=2, sort_keys=True)

    np.savez_compressed(
        output_path,
        equation=np.array(dataset.equation),
        trajectories=dataset.trajectories,
        x=dataset.x,
        t=dataset.t,
        epsilons=dataset.epsilons,
        mobilities=dataset.mobilities,
        seeds=dataset.seeds,
        train_indices=dataset.splits.train,
        val_indices=dataset.splits.val,
        test_indices=dataset.splits.test,
        metadata=np.array(metadata_json),
    )


def load_trajectory_dataset(path: str | Path) -> TrajectoryDataset:
    """Load a trajectory dataset saved by ``save_trajectory_dataset``."""
    input_path = Path(path)

    with np.load(input_path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"].item()))

        splits = SplitIndices(
            train=data["train_indices"].astype(np.int64),
            val=data["val_indices"].astype(np.int64),
            test=data["test_indices"].astype(np.int64),
        )

        return TrajectoryDataset(
            equation=str(data["equation"].item()),
            trajectories=data["trajectories"].astype(np.float64),
            x=data["x"].astype(np.float64),
            t=data["t"].astype(np.float64),
            epsilons=data["epsilons"].astype(np.float64),
            mobilities=data["mobilities"].astype(np.float64),
            seeds=data["seeds"].astype(np.int64),
            splits=splits,
            metadata=metadata,
        )


def metadata_from_dataset(path: str | Path) -> dict[str, Any]:
    """Read only the metadata from a saved trajectory dataset."""
    with np.load(Path(path), allow_pickle=False) as data:
        return json.loads(str(data["metadata"].item()))
