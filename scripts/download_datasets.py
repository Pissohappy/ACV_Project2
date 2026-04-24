import argparse
from pathlib import Path

from torchvision import datasets


DATA_ROOT = Path("./data")


def download_mnist():
    datasets.MNIST(root=str(DATA_ROOT / "mnist"), train=True, download=True)
    datasets.MNIST(root=str(DATA_ROOT / "mnist"), train=False, download=True)


def download_usps():
    datasets.USPS(root=str(DATA_ROOT / "usps"), train=True, download=True)
    datasets.USPS(root=str(DATA_ROOT / "usps"), train=False, download=True)


def download_svhn():
    datasets.SVHN(root=str(DATA_ROOT / "svhn"), split="train", download=True)
    datasets.SVHN(root=str(DATA_ROOT / "svhn"), split="test", download=True)


def check_directory(name: str, relative_path: str):
    path = DATA_ROOT / relative_path
    if path.exists():
        print(f"[ready] {name}: {path}")
    else:
        print(f"[missing] {name}: expected {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["mnist", "usps", "svhn", "office31", "officehome", "pacs"])
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    targets = ["mnist", "usps", "svhn", "office31", "officehome", "pacs"] if args.all else [args.dataset]
    for target in targets:
        if target == "mnist":
            download_mnist()
        elif target == "usps":
            download_usps()
        elif target == "svhn":
            download_svhn()
        elif target == "office31":
            check_directory("office31", "office31")
        elif target == "officehome":
            check_directory("officehome", "officehome")
        elif target == "pacs":
            check_directory("pacs", "pacs")


if __name__ == "__main__":
    main()
