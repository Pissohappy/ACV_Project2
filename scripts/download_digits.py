from torchvision import datasets

DATA_ROOT = "./data"

def download_mnist():
    datasets.MNIST(
        root=f"{DATA_ROOT}/mnist",
        train=True,
        download=True
    )
    datasets.MNIST(
        root=f"{DATA_ROOT}/mnist",
        train=False,
        download=True
    )

def download_usps():
    datasets.USPS(
        root=f"{DATA_ROOT}/usps",
        train=True,
        download=True
    )
    datasets.USPS(
        root=f"{DATA_ROOT}/usps",
        train=False,
        download=True
    )

def download_svhn():
    datasets.SVHN(
        root=f"{DATA_ROOT}/svhn",
        split="train",
        download=True
    )
    datasets.SVHN(
        root=f"{DATA_ROOT}/svhn",
        split="test",
        download=True
    )

if __name__ == "__main__":
    download_mnist()
    download_usps()
    download_svhn()
    print("MNIST, USPS, and SVHN downloaded successfully.")