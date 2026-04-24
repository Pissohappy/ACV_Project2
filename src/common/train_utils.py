from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn

from src.common.checkpoint import save_checkpoint
from src.common.metrics import compute_classification_metrics


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_optimizer(model: nn.Module, config: Dict):
    params = [p for p in model.parameters() if p.requires_grad]
    lr = config["training"].get("lr", config.get("clip_adapter", {}).get("lr", 1e-3))
    weight_decay = config["training"].get(
        "weight_decay", config.get("clip_adapter", {}).get("weight_decay", 1e-4)
    )
    optimizer_name = config["training"].get("optimizer", "adam").lower()
    if optimizer_name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)


def build_scheduler(optimizer, total_epochs: int, config: Dict):
    if config["training"].get("scheduler", "cosine") == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_epochs, 1))
    return None


@torch.no_grad()
def evaluate_classifier(model, loader, device, num_classes: int):
    model.eval()
    y_true, y_pred = [], []
    features, labels = [], []
    for images, targets in loader:
        images = images.to(device)
        logits, feats = model(images, return_features=True)
        preds = logits.argmax(dim=1).cpu().numpy()
        y_pred.extend(preds.tolist())
        y_true.extend(targets.numpy().tolist())
        features.append(feats.cpu().numpy())
        labels.extend(targets.numpy().tolist())
    metrics = compute_classification_metrics(y_true, y_pred, num_classes)
    metrics["features"] = np.concatenate(features, axis=0) if features else np.zeros((0, 2))
    metrics["labels"] = labels
    return metrics


def maybe_save_best(
    model: nn.Module,
    optimizer,
    epoch: int,
    metric_value: float,
    best_value: float,
    output_path: Path,
) -> float:
    if metric_value >= best_value:
        save_checkpoint(
            output_path,
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "metric_value": metric_value,
            },
        )
        return metric_value
    return best_value


def train_supervised_epoch(model, loader, optimizer, device, criterion) -> Tuple[float, float]:
    model.train()
    total_loss, total_correct, total_seen = 0.0, 0, 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(images)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_seen += len(images)
    return total_loss / max(total_seen, 1), total_correct / max(total_seen, 1)
