from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional

import matplotlib.pyplot as plt
import numpy as np
try:
    import seaborn as sns
except ImportError:  # pragma: no cover
    sns = None

try:
    from sklearn.manifold import TSNE
except ImportError:  # pragma: no cover
    TSNE = None


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_curves(history: List[Dict[str, float]], path: Path) -> None:
    if not history:
        return
    keys = [key for key in history[0].keys() if key != "epoch"]
    fig, axes = plt.subplots(len(keys), 1, figsize=(8, 3 * len(keys)))
    if len(keys) == 1:
        axes = [axes]
    epochs = [row["epoch"] for row in history]
    for ax, key in zip(axes, keys):
        ax.plot(epochs, [row.get(key, 0.0) for row in history], marker="o")
        ax.set_title(key)
        ax.set_xlabel("epoch")
    _save(fig, path)


def plot_confusion_matrix(cm: np.ndarray, path: Path, labels: Optional[List[str]] = None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    if sns is not None:
        sns.heatmap(cm, ax=axes[0], cmap="Blues")
    else:
        axes[0].imshow(cm, cmap="Blues")
    axes[0].set_title("Confusion Matrix")
    norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    if sns is not None:
        sns.heatmap(norm, ax=axes[1], cmap="Blues", vmin=0.0, vmax=1.0)
    else:
        axes[1].imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    axes[1].set_title("Normalized Confusion Matrix")
    if labels:
        for ax in axes:
            ax.set_xticks(np.arange(len(labels)) + 0.5)
            ax.set_yticks(np.arange(len(labels)) + 0.5)
            ax.set_xticklabels(labels, rotation=90)
            ax.set_yticklabels(labels, rotation=0)
            ax.set_xlabel("predicted")
            ax.set_ylabel("true")
    _save(fig, path)


def plot_pseudo_label_stats(rows: List[Dict[str, float]], path: Path) -> None:
    if not rows:
        return
    epochs = [row["epoch"] for row in rows]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    axes[0].plot(epochs, [row.get("selected_count", 0) for row in rows], marker="o")
    axes[0].set_title("Pseudo Label Count")
    axes[1].plot(epochs, [row.get("avg_confidence", 0.0) for row in rows], marker="o")
    axes[1].set_title("Average Confidence")
    axes[2].plot(epochs, [row.get("entropy", 0.0) for row in rows], marker="o")
    axes[2].set_title("Prediction Entropy")
    axes[3].bar(
        np.arange(len(rows[-1].get("class_distribution", []))),
        rows[-1].get("class_distribution", []),
    )
    axes[3].set_title("Last Epoch Class Distribution")
    _save(fig, path)


def plot_feature_projection(
    features: np.ndarray,
    labels: Iterable[int],
    domains: Iterable[str],
    path: Path,
    max_points: int = 1000,
) -> None:
    if len(features) == 0:
        return
    features = np.asarray(features)
    labels = np.asarray(list(labels))
    domains = np.asarray(list(domains))
    if len(features) > max_points:
        indices = np.linspace(0, len(features) - 1, max_points).astype(int)
        features = features[indices]
        labels = labels[indices]
        domains = domains[indices]
    if TSNE is not None:
        projected = TSNE(n_components=2, init="random", learning_rate="auto").fit_transform(features)
    else:
        centered = features - features.mean(axis=0, keepdims=True)
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        projected = centered @ vh[:2].T
    fig, ax = plt.subplots(figsize=(8, 6))
    for domain in sorted(set(domains.tolist())):
        mask = domains == domain
        scatter = ax.scatter(
            projected[mask, 0],
            projected[mask, 1],
            c=labels[mask],
            s=12,
            alpha=0.7,
            label=domain,
            cmap="tab20",
        )
    ax.legend()
    ax.set_title("Feature Projection")
    fig.colorbar(scatter, ax=ax)
    _save(fig, path)


def plot_qualitative_grid(samples: List[Dict[str, object]], path: Path) -> None:
    if not samples:
        return
    num = min(len(samples), 9)
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    axes = axes.flatten()
    for ax in axes[num:]:
        ax.axis("off")
    for ax, sample in zip(axes, samples[:num]):
        image = sample["image"]
        if image.ndim == 3 and image.shape[0] in (1, 3):
            image = np.transpose(image, (1, 2, 0))
        if image.shape[-1] == 1:
            image = image[..., 0]
            ax.imshow(image, cmap="gray")
        else:
            ax.imshow(image)
        ax.set_title(
            f"T:{sample['true']} P:{sample['pred']} C:{sample['confidence']:.2f}\n{sample['method']}"
        )
        ax.axis("off")
    _save(fig, path)
