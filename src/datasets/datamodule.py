from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split

from src.datasets.classnames import DIGIT_CLASSNAMES, OFFICE31_CLASSNAMES, PACS_CLASSNAMES
from src.datasets.digit_datasets import DigitPairDataset
from src.datasets.folder_dataset import FolderDomainDataset
from src.datasets.transforms import build_transforms


def _split_source_dataset(dataset: Dataset, val_ratio: float, seed: int):
    if val_ratio <= 0:
        return dataset, None
    val_size = max(1, int(len(dataset) * val_ratio))
    train_size = len(dataset) - val_size
    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset, [train_size, val_size], generator=generator)


def _classnames_for(config, target_dataset: Dataset) -> List[str]:
    name = config["dataset"]["name"]
    if name in {"mnist_usps", "svhn_mnist"}:
        return DIGIT_CLASSNAMES
    if name.startswith("office31"):
        return OFFICE31_CLASSNAMES
    if name.startswith("pacs"):
        return PACS_CLASSNAMES
    return [cls.replace("_", " ") for cls in target_dataset.classes]


def _build_digit_pair(config, seed: int) -> Dict[str, object]:
    source_name = config["dataset"]["source"]
    target_name = config["dataset"]["target"]
    root = Path(config["dataset"]["data_root"])
    source_force_rgb = source_name in {"mnist", "usps"} and config["dataset"]["channels"] == 3
    target_force_rgb = target_name in {"mnist", "usps"} and config["dataset"]["channels"] == 3
    train_tf = build_transforms(config, train=True)
    eval_tf = build_transforms(config, train=False)
    source_full = DigitPairDataset(source_name, str(root / source_name), True, train_tf, source_force_rgb)
    source_train, source_val = _split_source_dataset(
        source_full, config["dataset"].get("source_val_ratio", 0.2), seed
    )
    target_train = DigitPairDataset(target_name, str(root / target_name), True, eval_tf, target_force_rgb)
    target_test = DigitPairDataset(target_name, str(root / target_name), False, eval_tf, target_force_rgb)
    return {
        "source_train": source_train,
        "source_val": source_val,
        "target_train_unlabeled": target_train,
        "target_test": target_test,
        "classnames": DIGIT_CLASSNAMES,
    }


def _build_folder_pair(config, seed: int) -> Dict[str, object]:
    del seed
    root = Path(config["dataset"]["data_root"])
    train_tf = build_transforms(config, train=True)
    eval_tf = build_transforms(config, train=False)
    source_train = FolderDomainDataset(str(root / config["dataset"]["source_path"]), transform=train_tf)
    target_train = FolderDomainDataset(str(root / config["dataset"]["target_path"]), transform=eval_tf)
    source_train, source_val = _split_source_dataset(
        source_train, config["dataset"].get("source_val_ratio", 0.2), config.get("seed", 0)
    )
    target_test = target_train
    return {
        "source_train": source_train,
        "source_val": source_val,
        "target_train_unlabeled": target_train,
        "target_test": target_test,
        "classnames": _classnames_for(config, target_train),
    }


def build_dataloaders(config, seed: int):
    name = config["dataset"]["name"]
    batch_size = config["training"].get("batch_size", config.get("clip_adapter", {}).get("batch_size", 64))
    num_workers = config["training"].get("num_workers", 4)
    if name in {"mnist_usps", "svhn_mnist"}:
        datasets = _build_digit_pair(config, seed)
    else:
        datasets = _build_folder_pair(config, seed)

    def _loader(dataset, shuffle: bool):
        if dataset is None:
            return None
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True,
        )

    return {
        "source_train_loader": _loader(datasets["source_train"], True),
        "source_val_loader": _loader(datasets["source_val"], False),
        "target_train_unlabeled_loader": _loader(datasets["target_train_unlabeled"], False),
        "target_test_loader": _loader(datasets["target_test"], False),
        "num_classes": config["dataset"]["num_classes"],
        "classnames": datasets["classnames"],
    }
