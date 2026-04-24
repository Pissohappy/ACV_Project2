from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class TipAdapterResult:
    logits: torch.Tensor
    inference_time_per_sample: float


def build_cache(features: torch.Tensor, labels: torch.Tensor, num_classes: int):
    cache_values = F.one_hot(labels, num_classes=num_classes).float()
    return F.normalize(features, dim=-1), cache_values


def infer_tip_adapter(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    cache_keys: torch.Tensor,
    cache_values: torch.Tensor,
    alpha: float,
    beta: float,
    logit_scale: float,
) -> TipAdapterResult:
    start = time.perf_counter()
    clip_logits = logit_scale * image_features @ text_features.T
    affinity = image_features @ cache_keys.T
    cache_logits = torch.exp(-beta * (1.0 - affinity)) @ cache_values
    logits = clip_logits + alpha * cache_logits
    elapsed = time.perf_counter() - start
    return TipAdapterResult(logits=logits, inference_time_per_sample=elapsed / max(1, len(image_features)))
