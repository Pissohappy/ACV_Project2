from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.common.config import load_config, save_config
from src.common.logger import JsonlLogger, create_logger
from src.common.metrics import compute_classification_metrics
from src.common.registry import build_clip
from src.common.seed import set_seed
from src.common.train_utils import get_device
from src.common.visualization import plot_curves
from src.datasets.classnames import get_templates, normalize_classname
from src.datasets.datamodule import build_dataloaders
from src.task2_lmm.evaluate import save_feature_plot, save_qualitative_samples, save_task2_artifacts


def _build_text_features(clip_model, classnames, dataset_name, device):
    templates = get_templates(dataset_name)
    features = []
    for name in classnames:
        prompts = [template.format(normalize_classname(name)) for template in templates]
        text_features = clip_model.encode_text(prompts, device)
        features.append(text_features.mean(dim=0))
    stacked = torch.stack(features, dim=0)
    return stacked / stacked.norm(dim=-1, keepdim=True)


@torch.no_grad()
def evaluate_zero_shot(config_path: str, seed: int) -> Path:
    config = load_config(config_path)
    set_seed(seed)
    loaders = build_dataloaders(config, seed)
    device = get_device()
    output_dir = Path(config["output_root"]) / config["dataset"]["name"] / "clip_zero_shot" / str(seed)
    logger = create_logger(output_dir)
    JsonlLogger(output_dir / "training_log.jsonl").log({"epoch": 0, "stage": "zero_shot"})
    save_config(config, output_dir / "config.yaml")

    clip_model = build_clip(config).to(device)
    text_features = _build_text_features(clip_model, loaders["classnames"], config["dataset"]["name"], device)
    y_true, y_pred, features, labels = [], [], [], []
    qualitative = []
    for images, targets in loaders["target_test_loader"]:
        images = images.to(device)
        image_features = clip_model.encode_image(images)
        logits = config["clip"]["logit_scale"] * image_features @ text_features.T
        preds = logits.argmax(dim=1).cpu()
        probs = torch.softmax(logits, dim=1).cpu()
        y_true.extend(targets.numpy().tolist())
        y_pred.extend(preds.numpy().tolist())
        features.append(image_features.cpu().numpy())
        labels.extend(targets.numpy().tolist())
        for i in range(min(len(images), 2)):
            if len(qualitative) >= 9:
                break
            qualitative.append(
                {
                    "image": images[i].cpu().numpy(),
                    "true": int(targets[i]),
                    "pred": int(preds[i]),
                    "confidence": float(probs[i].max()),
                    "method": "clip_zero_shot",
                }
            )
    metrics = compute_classification_metrics(y_true, y_pred, loaders["num_classes"])
    metrics["features"] = np.concatenate(features, axis=0) if features else np.zeros((0, 2))
    metrics["labels"] = labels
    logger.info("zero-shot target_acc=%.4f", metrics["accuracy"])
    plot_curves([{"epoch": 0, "target_test_acc": metrics["accuracy"]}], output_dir / "curves.png")
    save_task2_artifacts(metrics, loaders["classnames"], output_dir, "clip_zero_shot")
    save_feature_plot(metrics, output_dir)
    save_qualitative_samples(qualitative, output_dir)
    return output_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    evaluate_zero_shot(args.config, args.seed)


if __name__ == "__main__":
    main()
