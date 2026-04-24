from torch import nn
import torch.nn.functional as F


class ClipAdapter(nn.Module):
    def __init__(self, dim: int, reduction: int = 4, alpha: float = 0.2):
        super().__init__()
        hidden = max(dim // reduction, 1)
        self.alpha = alpha
        self.adapter = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, image_features):
        adapted = self.adapter(image_features)
        output = self.alpha * adapted + (1.0 - self.alpha) * image_features
        return F.normalize(output, dim=-1)
