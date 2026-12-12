import torch
from torch.utils.data import Dataset


class SyntheticDataset(Dataset):
    """In-memory synthetic dataset for smoke-testing without downloading real data.

    Generates random float tensors as images and random integer labels.
    Supports both grayscale (in_chans=1) and RGB (in_chans=3) images.
    """

    def __init__(
        self,
        num_samples: int = 5000,
        img_size: int = 32,
        in_chans: int = 3,
        num_classes: int = 10,
        transform=None,
    ):
        self.num_samples = num_samples
        self.img_size = img_size
        self.in_chans = in_chans
        self.num_classes = num_classes
        # transform is accepted for API compatibility but not applied
        # (data is already a normalised-range tensor)
        torch.manual_seed(42)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        img = torch.randn(self.in_chans, self.img_size, self.img_size)
        label = torch.randint(0, self.num_classes, (1,)).item()
        return img, label
