from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.common.config import load_config, save_config
from src.common.logger import JsonlLogger, create_logger
from src.common.registry import build_model
from src.common.seed import set_seed
from src.common.train_utils import (
    build_optimizer,
    build_scheduler,
    evaluate_classifier,
    get_device,
    maybe_save_best,
    train_supervised_epoch,
)
from src.common.visualization import plot_curves, plot_pseudo_label_stats, plot_qualitative_grid
from src.datasets.datamodule import build_dataloaders
from src.task1_uda.evaluate import save_feature_plot, save_task1_artifacts
from src.task1_uda.methods import build_loss, build_regularization_loss, select_pseudo_labeled_data
from src.task1_uda.pseudo_label import generate_pseudo_labels, summarize_pseudo_labels


def _make_pseudo_loader(selected, batch_size: int):
    if not selected:
        return None
    images = torch.cat([item["images"] for item in selected], dim=0)
    labels = torch.cat([item["labels"] for item in selected], dim=0)
    dataset = TensorDataset(images, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def _train_self_training_epoch(model, source_loader, pseudo_loader, optimizer, device, config, method, criterion):
    model.train()
    total_loss, total_seen = 0.0, 0
    pseudo_iter = iter(pseudo_loader) if pseudo_loader is not None else None
    for source_images, source_labels in source_loader:
        source_images = source_images.to(device)
        source_labels = source_labels.to(device)
        source_logits = model(source_images)
        loss = config["loss"].get("lambda_source", 1.0) * criterion(source_logits, source_labels)
        if pseudo_iter is not None:
            try:
                target_images, target_labels = next(pseudo_iter)
            except StopIteration:
                pseudo_iter = iter(pseudo_loader)
                target_images, target_labels = next(pseudo_iter)
            target_images = target_images.to(device)
            target_labels = target_labels.to(device)
            target_logits = model(target_images)
            pseudo_loss = criterion(target_logits, target_labels)
            probs = F.softmax(target_logits, dim=1)
            reg_loss = build_regularization_loss(method, probs, config)
            loss = loss + config["loss"].get("lambda_target", 1.0) * pseudo_loss + reg_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(source_images)
        total_seen += len(source_images)
    return total_loss / max(total_seen, 1)


def run_self_training(config_path: str, seed: int, method: str) -> Path:
    config = load_config(config_path)
    set_seed(seed)
    config["seed"] = seed
    loaders = build_dataloaders(config, seed)
    device = get_device()
    output_dir = Path(config["output_root"]) / config["dataset"]["name"] / method / str(seed)
    logger = create_logger(output_dir)
    jsonl_logger = JsonlLogger(output_dir / "training_log.jsonl")
    save_config(config, output_dir / "config.yaml")

    model = build_model(config).to(device)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config["training"]["self_training_epochs"], config)
    criterion = build_loss()
    pseudo_rows_history = []
    curve_history = []
    best_acc = -1.0
    threshold = config["pseudo_label"]["threshold"]

    for epoch in range(1, config["training"]["self_training_epochs"] + 1):
        config["pseudo_label"]["threshold"] = threshold
        raw_rows = generate_pseudo_labels(model, loaders["target_train_unlabeled_loader"], device, loaders["num_classes"])
        selected = select_pseudo_labeled_data(method, raw_rows, config, loaders["num_classes"])
        if not selected:
            threshold = max(
                config["pseudo_label"]["min_threshold"],
                threshold - config["pseudo_label"]["threshold_decay"],
            )
            config["pseudo_label"]["threshold"] = threshold
            selected = select_pseudo_labeled_data(method, raw_rows, config, loaders["num_classes"])

        pseudo_loader = _make_pseudo_loader(selected, config["training"]["batch_size"])
        train_loss = _train_self_training_epoch(
            model,
            loaders["source_train_loader"],
            pseudo_loader,
            optimizer,
            device,
            config,
            method,
            criterion,
        )
        if scheduler is not None:
            scheduler.step()
        target_metrics = evaluate_classifier(model, loaders["target_test_loader"], device, loaders["num_classes"])
        source_metrics = (
            evaluate_classifier(model, loaders["source_val_loader"], device, loaders["num_classes"])
            if loaders["source_val_loader"] is not None
            else target_metrics
        )
        pseudo_summary = summarize_pseudo_labels(selected, epoch, loaders["num_classes"])
        pseudo_summary["threshold"] = config["pseudo_label"]["threshold"]
        pseudo_rows_history.append(pseudo_summary)
        history_row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "source_val_acc": source_metrics["accuracy"],
            "target_test_acc": target_metrics["accuracy"],
            "pseudo_count": pseudo_summary["selected_count"],
            "avg_confidence": pseudo_summary["avg_confidence"],
        }
        curve_history.append(history_row)
        jsonl_logger.log({**history_row, **pseudo_summary})
        best_acc = maybe_save_best(model, optimizer, epoch, target_metrics["accuracy"], best_acc, output_dir / "best_model.pt")
        logger.info("epoch=%s target_acc=%.4f pseudo=%s", epoch, target_metrics["accuracy"], pseudo_summary["selected_count"])

    pd.DataFrame(pseudo_rows_history).to_csv(output_dir / "pseudo_label_stats.csv", index=False)
    plot_pseudo_label_stats(pseudo_rows_history, output_dir / "pseudo_label_stats.png")
    plot_curves(curve_history, output_dir / "curves.png")
    save_task1_artifacts(target_metrics, loaders["classnames"], output_dir, method)
    save_feature_plot(source_metrics, target_metrics, output_dir)

    qualitative = []
    data_iter = iter(loaders["target_test_loader"])
    images, labels = next(data_iter)
    model.eval()
    with torch.no_grad():
        logits = model(images.to(device))
        probs = F.softmax(logits, dim=1).cpu()
    preds = probs.argmax(dim=1)
    confs = probs.max(dim=1).values
    for index in range(min(len(images), 9)):
        qualitative.append(
            {
                "image": images[index].numpy(),
                "true": int(labels[index]),
                "pred": int(preds[index]),
                "confidence": float(confs[index]),
                "method": method,
            }
        )
    plot_qualitative_grid(qualitative, output_dir / "qualitative_samples.png")
    return output_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--method", required=True, choices=["vanilla", "class_balanced", "confidence_regularized"])
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    run_self_training(args.config, args.seed, args.method)


if __name__ == "__main__":
    main()
