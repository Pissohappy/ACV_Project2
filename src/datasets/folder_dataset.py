from pathlib import Path

from torchvision.datasets import ImageFolder


class FolderDomainDataset(ImageFolder):
    def __init__(self, root: str, transform=None):
        root_path = Path(root)
        if not root_path.exists():
            raise FileNotFoundError(f"Dataset directory not found: {root_path}")
        super().__init__(root=str(root_path), transform=transform)
