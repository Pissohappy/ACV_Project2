def build_model(config):
    from src.models.cnn_digits import DigitCNN
    from src.models.resnet_classifier import ResNetClassifier

    model_type = config["model"]["type"]
    if model_type == "cnn_digits":
        return DigitCNN(
            in_channels=config["dataset"]["channels"],
            num_classes=config["dataset"]["num_classes"],
        )
    if model_type == "resnet50":
        return ResNetClassifier(
            num_classes=config["dataset"]["num_classes"],
            pretrained=config["model"].get("pretrained", True),
            freeze_backbone=config["model"].get("freeze_backbone", False),
            freeze_until_layer=config["model"].get("freeze_until_layer"),
        )
    raise ValueError(f"Unsupported model type: {model_type}")


def build_clip(config):
    from src.models.clip_backbone import ClipBackbone

    return ClipBackbone(
        backend=config["clip"].get("backend", "open_clip"),
        model_name=config["clip"]["model_name"],
        pretrained=config["clip"].get("pretrained"),
    )


def build_clip_adapter(feature_dim: int, config):
    from src.models.clip_adapter import ClipAdapter

    adapter_cfg = config["clip_adapter"]
    return ClipAdapter(
        dim=feature_dim,
        reduction=adapter_cfg.get("reduction", 4),
        alpha=adapter_cfg.get("alpha", 0.2),
    )
