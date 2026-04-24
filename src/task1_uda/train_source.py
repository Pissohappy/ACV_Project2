from __future__ import annotations

import argparse
from pathlib import Path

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
from src.datasets.datamodule import build_dataloaders
from src.task1_uda.evaluate import save_feature_plot, save_task1_artifacts
from src.task1_uda.methods import build_loss
from src.common.visualization import plot_curves


def run_source_training(config_path: str, seed: int, method: str = "source_only") -> Path:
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
    scheduler = build_scheduler(optimizer, config["training"]["source_epochs"], config)
    criterion = build_loss()
    best_acc = -1.0
    history = []

    for epoch in range(1, config["training"]["source_epochs"] + 1):
        train_loss, train_acc = train_supervised_epoch(
            model, loaders["source_train_loader"], optimizer, device, criterion
        )
        target_metrics = evaluate_classifier(
            model, loaders["target_test_loader"], device, loaders["num_classes"]
        )
        source_metrics = (
            evaluate_classifier(model, loaders["source_val_loader"], device, loaders["num_classes"])
            if loaders["source_val_loader"] is not None
            else target_metrics
        )
        history_row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "source_val_acc": source_metrics["accuracy"],
            "target_test_acc": target_metrics["accuracy"],
        }
        history.append(history_row)
        jsonl_logger.log(history_row)
        best_acc = maybe_save_best(model, optimizer, epoch, target_metrics["accuracy"], best_acc, output_dir / "best_model.pt")
        if scheduler is not None:
            scheduler.step()
        logger.info("epoch=%s train_loss=%.4f target_acc=%.4f", epoch, train_loss, target_metrics["accuracy"])

    target_metrics["source_val_acc"] = source_metrics["accuracy"]
    target_metrics["best_epoch"] = max(history, key=lambda row: row["target_test_acc"])["epoch"]
    save_task1_artifacts(target_metrics, loaders["classnames"], output_dir, method)
    save_feature_plot(source_metrics, target_metrics, output_dir)
    plot_curves(history, output_dir / "curves.png")
    return output_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--method", default="source_only")
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    run_source_training(args.config, args.seed, args.method)


if __name__ == "__main__":
    main()
