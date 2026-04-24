from torchvision import transforms


def build_transforms(config, train: bool):
    image_size = config["dataset"].get("image_size", 224)
    channels = config["dataset"].get("channels", 3)
    dataset_name = config["dataset"]["name"]
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    ops = [transforms.Resize((image_size, image_size))]
    if train:
        if image_size >= 64:
            ops.extend([transforms.RandomHorizontalFlip(), transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0))])
    if dataset_name in {"mnist_usps", "svhn_mnist"} and channels == 1:
        ops.append(transforms.ToTensor())
        ops.append(transforms.Normalize((0.5,), (0.5,)))
        return transforms.Compose(ops)

    ops.append(transforms.ToTensor())
    if channels == 1:
        ops.append(transforms.Grayscale(num_output_channels=1))
        ops.append(transforms.Normalize((0.5,), (0.5,)))
    else:
        ops.append(transforms.Normalize(mean, std))
    return transforms.Compose(ops)
