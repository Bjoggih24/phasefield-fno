"""PyTorch datasets for phase-field neural operator training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader, Dataset

from phaseops.data.generate import TrajectoryDataset
from phaseops.data.storage import load_trajectory_dataset

Array: TypeAlias = NDArray[np.float64]
SplitName: TypeAlias = Literal["train", "val", "test", "all"]


@dataclass(frozen=True)
class OneStepDatasetConfig:
    """
    Configuration for converting trajectories into one-step pairs.

    Parameters
    ----------
    include_x:
        Whether to include the spatial coordinate as an input channel.
    include_epsilon:
        Whether to include epsilon as a constant input channel.
    include_mobility:
        Whether to include mobility as a constant input channel.
    dtype:
        PyTorch dtype used for returned tensors.
    """

    include_x: bool = True
    include_epsilon: bool = True
    include_mobility: bool = False
    dtype: torch.dtype = torch.float32


class OneStepPairDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """
    Dataset of one-step PDE evolution pairs.

    Each sample is
        input = [u_k(x), optional x, optional epsilon, optional mobility]
        target = u_{k+1}(x)

    with shapes
        input: (n_grid, n_channels)
        target: (n_grid, 1)

    The dataset is created from full trajectories but split at the
    trajectory level, avoiding leakage.
    """

    def __init__(
        self,
        dataset: TrajectoryDataset,
        *,
        split: SplitName,
        config: OneStepDatasetConfig | None = None,
    ) -> None:
        self.dataset = dataset
        self.split = split
        self.config = config or OneStepDatasetConfig()

        if dataset.n_saved < 2:
            raise ValueError(
                "Need at least two saved time step to form one-step pairs."
            )

        trajectory_indices = self._select_trajectory_indices(split)
        n_pairs_per_trajectory = dataset.n_saved - 1

        self.pair_trajectory_indices = np.repeat(
            trajectory_indices,
            n_pairs_per_trajectory,
        ).astype(np.int64)

        self.pair_time_indices = np.tile(
            np.arange(n_pairs_per_trajectory, dtype=np.int64),
            trajectory_indices.size,
        )

    def _select_trajectory_indices(self, split: SplitName) -> NDArray[np.int64]:
        """Return trajectory indices for the repeated split."""
        if split == "train":
            return self.dataset.splits.train
        if split == "val":
            return self.dataset.splits.val
        if split == "test":
            return self.dataset.splits.test
        if split == "all":
            return np.arange(self.dataseet.n_trajectories, dtype=np.int64)

        raise ValueError(f"Unknown split {split!r}.")

    @property
    def n_channels(self) -> int:
        """Number of input channels returned by ``__getitem__``."""
        count = 1  # u_k

        if self.config.include_x:
            count += 1
        if self.config.include_epsilon:
            count += 1
        if self.config.include_mobility:
            count += 1

        return count

    def __len__(self) -> int:
        """Number of one-step pairs."""
        return int(self.pair_trajectory_indices.size)

    def pair_metadata(self, index: int) -> tuple[int, int]:
        """Return ``(trajectory_index, time_index)`` for a pair index."""
        if index < 0:
            index = len(self) + index

        if not 0 <= index < len(self):
            raise IndexError("Pair index out of range.")

        trajectory_index = int(self.pair_trajectory_indices[index])
        time_index = int(self.pair_time_indices[index])

        return trajectory_index, time_index

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one input-target pair"""
        trajectory_index, time_index = self.pair_metadata(index)

        u_k = self.dataset.trajectories[trajectory_index, time_index]
        u_next = self.dataset.trajectories[trajectory_index, time_index + 1]

        channels: list[Array] = [u_k[:, None]]

        if self.config.include_x:
            channels.append(self.dataset.x[:, None])

        if self.config.include_epsilon:
            epsilon = self.dataset.epsilons[trajectory_index]
            channels.append(
                np.full((self.dataset.n_grid, 1), epsilon, dtype=np.float64)
            )

        if self.config.include_mobility:
            mobility = self.dataset.mobilities[trajectory_index]
            channels.append(
                np.full((self.dataset.n_grid, 1), mobility, dtype=np.float64)
            )

        input_array = np.concatenate(channels, axis=-1)
        target_array = u_next[:, None]

        inputs = torch.as_tensor(input_array, dtype=self.config.dtype)
        targets = torch.as_tensor(target_array, dtype=self.config.dtype)

        return inputs, targets


def make_one_step_datasets(
    dataset: TrajectoryDataset,
    *,
    config: OneStepDatasetConfig | None = None,
) -> tuple[OneStepPairDataset, OneStepPairDataset, OneStepPairDataset]:
    """Create train/validation/test one-step datasets."""
    return (
        OneStepPairDataset(dataset, split="train", config=config),
        OneStepPairDataset(dataset, split="val", config=config),
        OneStepPairDataset(dataset, split="test", config=config),
    )


def load_one_step_datasets(
    path: str,
    *,
    config: OneStepDatasetConfig | None = None,
) -> tuple[OneStepPairDataset, OneStepPairDataset, OneStepPairDataset]:
    """Load a saved trajectory dataset and convert it to one-step datasets."""
    dataset = load_trajectory_dataset(path)
    return make_one_step_datasets(dataset, config=config)


def make_dataloaders(
    dataset: TrajectoryDataset,
    *,
    batch_size: int,
    config: OneStepDatasetConfig | None = None,
    shuffle_train: bool = True,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/validation/test PyTorch DataLoaders."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    train_dataset, val_dataset, test_dataset = make_one_step_datasets(
        dataset,
        config=config,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, val_loader, test_loader
