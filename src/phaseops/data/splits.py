"""Train/validation/test splitting utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

IntArray: TypeAlias = NDArray[np.int64]


@dataclass(frozen=True)
class SplitIndices:
    """Trajectory-level train/validation/test split indices."""

    train: IntArray
    val: IntArray
    test: IntArray

    def __post_init__(self) -> None:
        if self.train.ndim != 1 or self.val.ndim != 1 or self.test.ndim != 1:
            raise ValueError("Split arrays must be one-dimensional.")

        all_indices = np.concatenate([self.train, self.val, self.test])

        if all_indices.size == 0:
            raise ValueError("At least one split index is required.")

        unique = np.unique(all_indices)

        if unique.size != all_indices.size:
            raise ValueError("Split indices must be disjoint.")

    @property
    def n_total(self) -> int:
        """Total number of indices across all splits."""
        return int(self.train.size + self.val.size + self.test.size)


def make_random_splits(
    n_items: int,
    *,
    train_fraction: float = 0.7,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 0,
) -> SplitIndices:
    """
    Create random disjoint train/validation/test splits.

    Splits are made at the trajectory level, not at the one-step-pair level.
    This is important because adjacent time steps from the same trajectory are
    highly correlated.
    """
    if n_items <= 0:
        raise ValueError("n_items must be positive.")

    fractions = np.array(
        [train_fraction, val_fraction, test_fraction], dtype=np.float64
    )

    if np.any(fractions < 0.0):
        raise ValueError("Split fractions must be non-negative.")
    if not np.isclose(np.sum(fractions), 1.0):
        raise ValueError("Split fractions must sum to 1.")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_items).astype(np.int64)

    n_train = int(np.floor(train_fraction * n_items))
    n_val = int(np.floor(val_fraction * n_items))

    # Put all leftover items into the test set.
    train = indices[:n_train]
    val = indices[n_train : n_train + n_val]
    test = indices[n_train + n_val :]

    # Avoid empty train split.
    if train.size == 0:
        raise ValueError("Train split is empty; increase n_items or train_fraction.")

    return SplitIndices(train=train, val=val, test=test)
