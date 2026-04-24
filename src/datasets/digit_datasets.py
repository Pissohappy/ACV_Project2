from __future__ import annotations

from typing import Callable, Optional

from torch.utils.data import Dataset
from torchvision import datasets, transforms


class DigitPairDataset(Dataset):
    def __init__(
        self,
        dataset_name: str,
        root: str,
        train: bool,
        transform: Optional[Callable] = None,
        force_rgb: bool = False,
    ) -> None:
        self.dataset_name = dataset_name
        self.transform = transform
        if dataset_name == "mnist":
            self.dataset = datasets.MNIST(root=root, train=train, download=True)
        elif dataset_name == "usps":
            self.dataset = datasets.USPS(root=root, train=train, download=True)
        elif dataset_name == "svhn":
            split = "train" if train else "test"
            self.dataset = datasets.SVHN(root=root, split=split, download=True)
        else:
            raise ValueError(f"Unsupported digit dataset: {dataset_name}")
        self.force_rgb = force_rgb
        self.to_rgb = transforms.Grayscale(num_output_channels=3)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        if self.force_rgb and getattr(image, "mode", None) != "RGB":
            image = self.to_rgb(image)
        if self.transform is not None:
            image = self.transform(image)
        return image, int(label)
