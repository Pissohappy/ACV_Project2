from __future__ import annotations

from torch import nn

from src.task1_uda.pseudo_label import select_class_balanced, select_vanilla


def select_pseudo_labeled_data(method: str, rows, config, num_classes: int):
    if method == "vanilla" or method == "confidence_regularized":
        pseudo_cfg = config["pseudo_label"]
        return select_vanilla(rows, pseudo_cfg["threshold"])
    if method == "class_balanced":
        class_cfg = config["class_balanced"]
        return select_class_balanced(
            rows,
            num_classes=num_classes,
            top_ratio=class_cfg.get("top_ratio", 0.2),
            min_per_class=class_cfg.get("min_per_class", 5),
        )
    raise ValueError(f"Unsupported self-training method: {method}")


def build_regularization_loss(method: str, probs, config):
    if method != "confidence_regularized":
        return probs.new_tensor(0.0)
    reg_cfg = config["confidence_regularization"]
    reg_type = reg_cfg.get("type", "entropy_minimization")
    if reg_type == "entropy_minimization":
        return reg_cfg.get("lambda_entropy", 0.01) * (-(probs * probs.clamp_min(1e-8).log()).sum(dim=1).mean())
    target_conf = reg_cfg.get("target_confidence", 0.9)
    return reg_cfg.get("lambda_conf", 0.01) * ((probs.max(dim=1).values - target_conf) ** 2).mean()


def build_loss():
    return nn.CrossEntropyLoss()
