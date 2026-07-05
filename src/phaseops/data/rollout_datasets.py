"""Short-rollout PyTorch datasets for phase-field neural-operator training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader, Dataset

from phaseops.data.generate import TrajectoryDataset

Array: TypeAlias = NDArray[np.float64]
SplitName: TypeAlias = Literal["train", "val", "test", "all"]


@dataclass(frozen=True)
class ShortRolloutDatasetConfig:
    """
    Configuration for converting trajectories into short rollout windows.

    Each sample contains one input state u_k and a sequence of future targets

        [u_{k+1}, ..., u_{k+K}].

    The model is then unrolled autoregressively for K steps during training.
    """

    rollout_steps: int = 3
    include_x: bool = True
    include_epsilon: bool = True
    include_mobility: bool = False
    dtype: torch.dtype = torch.float32

    def __post_init__(self) -> None:
        if self.rollout_steps <= 0:
            raise ValueError("rollout_steps must be positive.")


class ShortRolloutDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """
    Dataset of short autoregressive rollout windows.

    Each sample is

        input:
            [u_k(x), optional x, optional epsilon, optional mobility]
            shape (n_grid, n_channels)

        targets:
            [u_{k+1}(x), ..., u_{k+K}(x)]
            shape (rollout_steps, n_grid, 1)

    Splits are still applied at the trajectory level to avoid leakage.
    """

    def __init__(
        self,
        dataset: TrajectoryDataset,
        *,
        split: SplitName,
        config: ShortRolloutDatasetConfig | None = None,
    ) -> None:
        self.dataset = dataset
        self.split = split
        self.config = config or ShortRolloutDatasetConfig()

        if dataset.n_saved < self.config.rollout_steps + 1:
            raise ValueError(
                "Need at least rollout_steps + 1 saved states to form rollout windows."
            )

        trajectory_indices = self._select_trajectory_indices(split)
        n_windows_per_trajectory = dataset.n_saved - self.config.rollout_steps

        self.window_trajectory_indices = np.repeat(
            trajectory_indices,
            n_windows_per_trajectory,
        ).astype(np.int64)

        self.window_start_indices = np.tile(
            np.arange(n_windows_per_trajectory, dtype=np.int64),
            trajectory_indices.size,
        )

    def _select_trajectory_indices(self, split: SplitName) -> NDArray[np.int64]:
        if split == "train":
            return self.dataset.splits.train
        if split == "val":
            return self.dataset.splits.val
        if split == "test":
            return self.dataset.splits.test
        if split == "all":
            return np.arange(self.dataset.n_trajectories, dtype=np.int64)

        raise ValueError(f"Unknown split {split!r}.")

    @property
    def n_channels(self) -> int:
        count = 1

        if self.config.include_x:
            count += 1
        if self.config.include_epsilon:
            count += 1
        if self.config.include_mobility:
            count += 1

        return count

    def __len__(self) -> int:
        return int(self.window_trajectory_indices.size)

    def window_metadata(self, index: int) -> tuple[int, int]:
        if index < 0:
            index = len(self) + index

        if not 0 <= index < len(self):
            raise IndexError("Window index out of range.")

        trajectory_index = int(self.window_trajectory_indices[index])
        start_index = int(self.window_start_indices[index])

        return trajectory_index, start_index

    def _build_input_array(self, trajectory_index: int, time_index: int) -> Array:
        u_k = self.dataset.trajectories[trajectory_index, time_index]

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

        return np.concatenate(channels, axis=-1)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        trajectory_index, start_index = self.window_metadata(index)

        input_array = self._build_input_array(trajectory_index, start_index)

        target_array = self.dataset.trajectories[
            trajectory_index,
            start_index + 1 : start_index + self.config.rollout_steps + 1,
        ]
        target_array = target_array[..., None]

        inputs = torch.as_tensor(input_array, dtype=self.config.dtype)
        targets = torch.as_tensor(target_array, dtype=self.config.dtype)

        return inputs, targets


def make_short_rollout_datasets(
    dataset: TrajectoryDataset,
    *,
    config: ShortRolloutDatasetConfig | None = None,
) -> tuple[ShortRolloutDataset, ShortRolloutDataset, ShortRolloutDataset]:
    """Create train/validation/test short-rollout datasets."""
    return (
        ShortRolloutDataset(dataset, split="train", config=config),
        ShortRolloutDataset(dataset, split="val", config=config),
        ShortRolloutDataset(dataset, split="test", config=config),
    )


def make_short_rollout_dataloaders(
    dataset: TrajectoryDataset,
    *,
    batch_size: int,
    config: ShortRolloutDatasetConfig | None = None,
    shuffle_train: bool = True,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/validation/test short-rollout dataloaders."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    train_dataset, val_dataset, test_dataset = make_short_rollout_datasets(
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
