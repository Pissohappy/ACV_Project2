from torch import nn
from torchvision.models import ResNet50_Weights, resnet50


class ResNetClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        freeze_until_layer: str | None = None,
    ) -> None:
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        self.backbone = resnet50(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)
        if freeze_backbone:
            for name, param in self.backbone.named_parameters():
                if not name.startswith("fc."):
                    param.requires_grad = False
        elif freeze_until_layer:
            frozen = {"conv1", "bn1", "layer1", "layer2", "layer3"}
            for name, param in self.backbone.named_parameters():
                prefix = name.split(".")[0]
                if prefix in frozen and prefix != "fc":
                    param.requires_grad = False
                if prefix == freeze_until_layer:
                    break

    def forward(self, x, return_features: bool = False):
        feats = self.backbone.conv1(x)
        feats = self.backbone.bn1(feats)
        feats = self.backbone.relu(feats)
        feats = self.backbone.maxpool(feats)
        feats = self.backbone.layer1(feats)
        feats = self.backbone.layer2(feats)
        feats = self.backbone.layer3(feats)
        feats = self.backbone.layer4(feats)
        feats = self.backbone.avgpool(feats).flatten(1)
        logits = self.backbone.fc(feats)
        if return_features:
            return logits, feats
        return logits
