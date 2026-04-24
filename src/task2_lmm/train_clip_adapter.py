from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.common.checkpoint import save_checkpoint
from src.common.config import load_config, save_config
from src.common.logger import JsonlLogger, create_logger
from src.common.metrics import compute_classification_metrics
from src.common.registry import build_clip, build_clip_adapter
from src.common.seed import set_seed
from src.common.train_utils import get_device
from src.common.visualization import plot_curves
from src.datasets.classnames import get_templates, normalize_classname
from src.datasets.datamodule import build_dataloaders
from src.task2_lmm.evaluate import save_feature_plot, save_qualitative_samples, save_task2_artifacts


def _text_features(clip_model, classnames, dataset_name, device):
    templates = get_templates(dataset_name)
    rows = []
    for name in classnames:
        prompts = [template.format(normalize_classname(name)) for template in templates]
        rows.append(clip_model.encode_text(prompts, device).mean(dim=0))
    stacked = torch.stack(rows, dim=0)
    return stacked / stacked.norm(dim=-1, keepdim=True)


def run_clip_adapter(config_path: str, seed: int) -> Path:
    config = load_config(config_path)
    set_seed(seed)
    loaders = build_dataloaders(config, seed)
    device = get_device()
    output_dir = Path(config["output_root"]) / config["dataset"]["name"] / "clip_adapter" / str(seed)
    logger = create_logger(output_dir)
    jsonl = JsonlLogger(output_dir / "training_log.jsonl")
    save_config(config, output_dir / "config.yaml")

    clip_model = build_clip(config).to(device)
    text_features = _text_features(clip_model, loaders["classnames"], config["dataset"]["name"], device)
    adapter = build_clip_adapter(clip_model.feature_dim, config).to(device)
    optimizer = torch.optim.Adam(
        adapter.parameters(),
        lr=config["clip_adapter"]["lr"],
        weight_decay=config["clip_adapter"]["weight_decay"],
    )
    criterion = nn.CrossEntropyLoss()
    history = []
    best_acc = -1.0

    for epoch in range(1, config["clip_adapter"]["train_epochs"] + 1):
        adapter.train()
        total_loss = 0.0
        total_seen = 0
        for images, labels in loaders["source_train_loader"]:
            images = images.to(device)
            labels = labels.to(device)
            with torch.no_grad():
                image_features = clip_model.encode_image(images)
            adapted = adapter(image_features)
            logits = config["clip"]["logit_scale"] * adapted @ text_features.T
            loss = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(images)
            total_seen += len(images)

        metrics, qualitative = evaluate_clip_adapter(adapter, clip_model, text_features, loaders["target_test_loader"], device, loaders["num_classes"])
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(total_seen, 1),
            "target_test_acc": metrics["accuracy"],
        }
        history.append(row)
        jsonl.log(row)
        if metrics["accuracy"] >= best_acc:
            best_acc = metrics["accuracy"]
            save_checkpoint(output_dir / "best_model.pt", {"adapter_state": adapter.state_dict(), "epoch": epoch})
        logger.info("epoch=%s target_acc=%.4f", epoch, metrics["accuracy"])

    metrics, qualitative = evaluate_clip_adapter(adapter, clip_model, text_features, loaders["target_test_loader"], device, loaders["num_classes"])
    plot_curves(history, output_dir / "curves.png")
    save_task2_artifacts(metrics, loaders["classnames"], output_dir, "clip_adapter")
    save_feature_plot(metrics, output_dir)
    save_qualitative_samples(qualitative, output_dir)
    return output_dir


@torch.no_grad()
def evaluate_clip_adapter(adapter, clip_model, text_features, loader, device, num_classes):
    adapter.eval()
    y_true, y_pred, features, labels = [], [], [], []
    qualitative = []
    for images, targets in loader:
        images = images.to(device)
        image_features = clip_model.encode_image(images)
        adapted = adapter(image_features)
        logits = 100.0 * adapted @ text_features.T
        probs = torch.softmax(logits, dim=1).cpu()
        preds = logits.argmax(dim=1).cpu()
        y_true.extend(targets.numpy().tolist())
        y_pred.extend(preds.numpy().tolist())
        features.append(adapted.cpu().numpy())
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
                    "method": "clip_adapter",
                }
            )
    metrics = compute_classification_metrics(y_true, y_pred, num_classes)
    metrics["features"] = np.concatenate(features, axis=0) if features else np.zeros((0, 2))
    metrics["labels"] = labels
    return metrics, qualitative


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    run_clip_adapter(args.config, args.seed)


if __name__ == "__main__":
    main()
