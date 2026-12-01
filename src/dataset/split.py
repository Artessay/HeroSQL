from __future__ import annotations

import random
from collections import defaultdict
from typing import Protocol, Sized

from torch.utils.data import Subset


class GroupedDataset(Sized, Protocol):
    @property
    def group_ids(self) -> list[str]: ...


def split_dataset_by_group(
    dataset: GroupedDataset,
    *,
    val_fraction: float = 0.2,
    seed: int = 2025,
) -> tuple[Subset, Subset]:
    """Deterministically split complete question groups into train and val."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    if len(dataset.group_ids) != len(dataset):
        raise ValueError("group_ids length must match dataset length")

    indices_by_group: dict[str, list[int]] = defaultdict(list)
    for index, group_id in enumerate(dataset.group_ids):
        indices_by_group[group_id].append(index)

    group_ids = sorted(indices_by_group)
    if len(group_ids) < 2:
        raise ValueError("At least two source-question groups are required for train/val split")
    random.Random(seed).shuffle(group_ids)

    num_val_groups = round(len(group_ids) * val_fraction)
    num_val_groups = min(max(num_val_groups, 1), len(group_ids) - 1)
    val_groups = set(group_ids[:num_val_groups])

    train_indices = []
    val_indices = []
    for group_id, indices in indices_by_group.items():
        target = val_indices if group_id in val_groups else train_indices
        target.extend(indices)

    # Preserve source order inside each split for reproducibility. Training
    # randomness remains the DataLoader sampler's responsibility.
    train_indices.sort()
    val_indices.sort()
    return Subset(dataset, train_indices), Subset(dataset, val_indices)
