from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from src.common.metrics import class_distribution, kl_to_uniform, softmax_entropy


@torch.no_grad()
def generate_pseudo_labels(model, loader, device, num_classes: int):
    model.eval()
    rows = []
    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        probs = F.softmax(logits, dim=1)
        confs, preds = probs.max(dim=1)
        rows.append(
            {
                "images": images.cpu(),
                "true_labels": labels.clone(),
                "pred_labels": preds.cpu(),
                "confidences": confs.cpu(),
                "probabilities": probs.cpu(),
            }
        )
    return rows


def select_vanilla(rows, threshold: float):
    selected = []
    for row in rows:
        mask = row["confidences"] >= threshold
        if mask.any():
            selected.append(
                {
                    "images": row["images"][mask],
                    "labels": row["pred_labels"][mask],
                    "true_labels": row["true_labels"][mask],
                    "confidences": row["confidences"][mask],
                    "probabilities": row["probabilities"][mask],
                }
            )
    return selected


def select_class_balanced(rows, num_classes: int, top_ratio: float, min_per_class: int):
    by_class = defaultdict(list)
    for row in rows:
        for idx in range(len(row["pred_labels"])):
            cls = int(row["pred_labels"][idx])
            by_class[cls].append(
                (
                    float(row["confidences"][idx]),
                    row["images"][idx],
                    row["pred_labels"][idx],
                    row["true_labels"][idx],
                    row["probabilities"][idx],
                )
            )
    selected = []
    for class_id in range(num_classes):
        items = sorted(by_class[class_id], key=lambda x: x[0], reverse=True)
        top_k = max(min_per_class, int(np.ceil(len(items) * top_ratio)))
        for conf, image, pred_label, true_label, prob in items[:top_k]:
            selected.append(
                {
                    "images": image.unsqueeze(0),
                    "labels": pred_label.unsqueeze(0),
                    "true_labels": true_label.unsqueeze(0),
                    "confidences": torch.tensor([conf]),
                    "probabilities": prob.unsqueeze(0),
                }
            )
    return selected


def summarize_pseudo_labels(selected, epoch: int, num_classes: int):
    if not selected:
        return {
            "epoch": epoch,
            "selected_count": 0,
            "avg_confidence": 0.0,
            "entropy": 0.0,
            "class_distribution": [0] * num_classes,
            "pseudo_label_accuracy": 0.0,
            "kl_to_uniform": 0.0,
        }
    confidences = torch.cat([item["confidences"] for item in selected]).numpy()
    pred_labels = torch.cat([item["labels"] for item in selected]).numpy()
    true_labels = torch.cat([item["true_labels"] for item in selected]).numpy()
    probs = torch.cat([item["probabilities"] for item in selected]).numpy()
    distribution = class_distribution(pred_labels.tolist(), num_classes)
    return {
        "epoch": epoch,
        "selected_count": int(len(confidences)),
        "avg_confidence": float(confidences.mean()),
        "entropy": float(softmax_entropy(probs).mean()),
        "class_distribution": distribution,
        "pseudo_label_accuracy": float((pred_labels == true_labels).mean()),
        "kl_to_uniform": kl_to_uniform(distribution),
    }
