from __future__ import annotations

from pathlib import Path

import numpy as np

from src.common.config import save_json
from src.common.visualization import plot_confusion_matrix, plot_feature_projection, plot_qualitative_grid


def save_task1_artifacts(metrics: dict, classnames: list[str], output_dir: Path, method: str) -> None:
    save_json(
        {
            "method": method,
            "target_acc": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "per_class_acc": metrics["per_class_accuracy"],
            "confusion_matrix": metrics["confusion_matrix"],
        },
        output_dir / "metrics.json",
    )
    plot_confusion_matrix(np.asarray(metrics["confusion_matrix"]), output_dir / "confusion_matrix.png", classnames)


def save_feature_plot(source_metrics: dict, target_metrics: dict, output_dir: Path) -> None:
    features = np.concatenate([source_metrics["features"], target_metrics["features"]], axis=0)
    labels = source_metrics["labels"] + target_metrics["labels"]
    domains = ["source"] * len(source_metrics["labels"]) + ["target"] * len(target_metrics["labels"])
    plot_feature_projection(features, labels, domains, output_dir / "tsne_source_target.png")


def save_qualitative_samples(samples: list[dict], output_dir: Path) -> None:
    plot_qualitative_grid(samples, output_dir / "qualitative_samples.png")
