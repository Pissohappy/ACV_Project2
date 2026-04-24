from __future__ import annotations

import open_clip
import torch


class ClipBackbone:
    def __init__(self, backend: str, model_name: str, pretrained: str | None = None):
        if backend != "open_clip":
            raise ValueError("Only open_clip is implemented in this repository.")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name=model_name,
            pretrained=pretrained,
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()

    @property
    def feature_dim(self) -> int:
        return self.model.text_projection.shape[1]

    def to(self, device):
        self.model = self.model.to(device)
        return self

    @torch.no_grad()
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        features = self.model.encode_image(images)
        return features / features.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def encode_text(self, prompts: list[str], device) -> torch.Tensor:
        tokens = self.tokenizer(prompts).to(device)
        features = self.model.encode_text(tokens)
        return features / features.norm(dim=-1, keepdim=True)
