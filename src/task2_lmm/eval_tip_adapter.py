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
from src.models.tip_adapter import build_cache, infer_tip_adapter
from src.task2_lmm.evaluate import save_feature_plot, save_qualitative_samples, save_task2_artifacts


def _text_features(clip_model, classnames, dataset_name, device):
    templates = get_templates(dataset_name)
    rows = []
    for name in classnames:
        prompts = [template.format(normalize_classname(name)) for template in templates]
        rows.append(clip_model.encode_text(prompts, device).mean(dim=0))
    stacked = torch.stack(rows, dim=0)
    return stacked / stacked.norm(dim=-1, keepdim=True)


@torch.no_grad()
def _extract_features(clip_model, loader, device):
    features, labels = [], []
    for images, target in loader:
        features.append(clip_model.encode_image(images.to(device)).cpu())
        labels.append(target)
    return torch.cat(features, dim=0), torch.cat(labels, dim=0)


@torch.no_grad()
def run_tip_adapter(config_path: str, seed: int) -> Path:
    config = load_config(config_path)
    set_seed(seed)
    loaders = build_dataloaders(config, seed)
    device = get_device()
    output_dir = Path(config["output_root"]) / config["dataset"]["name"] / "tip_adapter" / str(seed)
    logger = create_logger(output_dir)
    JsonlLogger(output_dir / "training_log.jsonl").log({"epoch": 0, "stage": "tip_adapter"})
    save_config(config, output_dir / "config.yaml")

    clip_model = build_clip(config).to(device)
    text_features = _text_features(clip_model, loaders["classnames"], config["dataset"]["name"], device)
    source_features, source_labels = _extract_features(clip_model, loaders["source_train_loader"], device)
    cache_keys, cache_values = build_cache(source_features, source_labels, loaders["num_classes"])

    alpha_values = config["tip_adapter"]["alpha_grid"] if config["tip_adapter"]["search_hparams"] else [config["tip_adapter"]["alpha"]]
    beta_values = config["tip_adapter"]["beta_grid"] if config["tip_adapter"]["search_hparams"] else [config["tip_adapter"]["beta"]]
    best_pair = (config["tip_adapter"]["alpha"], config["tip_adapter"]["beta"])
    best_acc = -1.0

    if loaders["source_val_loader"] is not None:
        val_features, val_labels = _extract_features(clip_model, loaders["source_val_loader"], device)
        for alpha in alpha_values:
            for beta in beta_values:
                result = infer_tip_adapter(
                    image_features=val_features.to(device),
                    text_features=text_features,
                    cache_keys=cache_keys.to(device),
                    cache_values=cache_values.to(device),
                    alpha=alpha,
                    beta=beta,
                    logit_scale=config["clip"]["logit_scale"],
                )
                preds = result.logits.argmax(dim=1).cpu().numpy()
                acc = float((preds == val_labels.numpy()).mean())
                if acc >= best_acc:
                    best_acc = acc
                    best_pair = (alpha, beta)

    y_true, y_pred, qualitative = [], [], []
    target_features, target_labels = _extract_features(clip_model, loaders["target_test_loader"], device)
    result = infer_tip_adapter(
        image_features=target_features.to(device),
        text_features=text_features,
        cache_keys=cache_keys.to(device),
        cache_values=cache_values.to(device),
        alpha=best_pair[0],
        beta=best_pair[1],
        logit_scale=config["clip"]["logit_scale"],
    )
    probs = torch.softmax(result.logits, dim=1).cpu()
    preds = result.logits.argmax(dim=1).cpu()
    y_true = target_labels.numpy().tolist()
    y_pred = preds.numpy().tolist()
    for idx in range(min(len(target_labels), 9)):
        image = loaders["target_test_loader"].dataset[idx][0]
        qualitative.append(
            {
                "image": image.numpy(),
                "true": int(target_labels[idx]),
                "pred": int(preds[idx]),
                "confidence": float(probs[idx].max()),
                "method": "tip_adapter",
            }
        )
    metrics = compute_classification_metrics(y_true, y_pred, loaders["num_classes"])
    metrics["features"] = target_features.numpy()
    metrics["labels"] = y_true
    metrics["best_alpha"] = best_pair[0]
    metrics["best_beta"] = best_pair[1]
    metrics["cache_size"] = int(cache_keys.shape[0])
    metrics["feature_dim"] = int(cache_keys.shape[1])
    metrics["inference_time_per_sample"] = result.inference_time_per_sample
    logger.info("tip-adapter target_acc=%.4f alpha=%.2f beta=%.2f", metrics["accuracy"], best_pair[0], best_pair[1])

    plot_curves([{"epoch": 0, "target_test_acc": metrics["accuracy"]}], output_dir / "curves.png")
    save_task2_artifacts(metrics, loaders["classnames"], output_dir, "tip_adapter")
    save_feature_plot(metrics, output_dir)
    save_qualitative_samples(qualitative, output_dir)
    return output_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    run_tip_adapter(args.config, args.seed)


if __name__ == "__main__":
    main()
