from __future__ import annotations

from pathlib import Path

import numpy as np

from src.common.config import save_json
from src.common.visualization import plot_confusion_matrix, plot_feature_projection, plot_qualitative_grid


def save_task2_artifacts(metrics: dict, classnames: list[str], output_dir: Path, method: str) -> None:
    payload = {
        "method": method,
        "target_acc": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "per_class_acc": metrics["per_class_accuracy"],
        "confusion_matrix": metrics["confusion_matrix"],
    }
    for key in ["best_alpha", "best_beta", "cache_size", "feature_dim", "inference_time_per_sample"]:
        if key in metrics:
            payload[key] = metrics[key]
    save_json(payload, output_dir / "metrics.json")
    plot_confusion_matrix(np.asarray(metrics["confusion_matrix"]), output_dir / "confusion_matrix.png", classnames)


def save_feature_plot(metrics: dict, output_dir: Path) -> None:
    plot_feature_projection(metrics["features"], metrics["labels"], ["target"] * len(metrics["labels"]), output_dir / "tsne_clip_features.png")


def save_qualitative_samples(samples: list[dict], output_dir: Path) -> None:
    plot_qualitative_grid(samples, output_dir / "qualitative_samples.png")
