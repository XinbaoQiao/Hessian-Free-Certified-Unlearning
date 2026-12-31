"""Sampling and labels in dataset query order."""
import random

import torch
from torch.utils.data import ConcatDataset, Subset


def reduce_dataset_size(dataset, max_samples, random_seed):
    generator = torch.Generator().manual_seed(random_seed)
    indices = torch.randperm(len(dataset), generator=generator)[:max_samples].tolist()
    return Subset(dataset, indices)


def sample_dataset_size(dataset, random_seed, indices_to_unlearn):
    return Subset(dataset, list(map(int, indices_to_unlearn)))


def get_non_overlapping_subsets(dataset, subdataset_train, num_new_data, random_seed):
    if subdataset_train.dataset is not dataset:
        raise ValueError("Subsets must refer to the same source dataset")
    used = set(map(int, subdataset_train.indices))
    available = [i for i in range(len(dataset)) if i not in used]
    indices = random.Random(random_seed).sample(available, num_new_data)
    return Subset(dataset, indices)


def ordered_targets(dataset):
    """Resolve nested subset indices before concatenating the corresponding labels."""
    if isinstance(dataset, Subset):
        labels = ordered_targets(dataset.dataset)
        return labels[torch.as_tensor(dataset.indices, dtype=torch.long)]
    if isinstance(dataset, ConcatDataset):
        return torch.cat([ordered_targets(child) for child in dataset.datasets])
    for key in ("targets", "labels", "label", "y"):
        if hasattr(dataset, key):
            return torch.as_tensor(getattr(dataset, key), dtype=torch.long).reshape(-1)
    return torch.tensor([int(dataset[i][1]) for i in range(len(dataset))])
