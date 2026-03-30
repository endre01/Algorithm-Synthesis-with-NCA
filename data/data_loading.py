from torch.utils.data import Dataset, DataLoader
from collections import defaultdict


# --------------------------------------------
# Datasets and Loaders
# --------------------------------------------
class GroupDataset(Dataset):
    """
    Dataset for a single group .
    Each sample is (input_tensor, output_tensor).
    
    """
    def __init__(self, samples):
        self.samples = samples  # list of (in, out) tuples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def create_loaders(groups, batch_size=32, num_workers=0):
    """
    loaders for each group
    
    """

    loaders = {}
    for key, samples in groups.items():
        dataset = GroupDataset(samples)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )
        loaders[key] = loader
    return loaders


def data_size(loaders):
    """
    counts the number of samples, and batches for all loaders
    """

    num_samples = 0
    num_batches = 0

    for key, loader in loaders.items():
        num_samples += len(loader.dataset)
        num_batches += len(loader)

    return num_samples, num_batches








