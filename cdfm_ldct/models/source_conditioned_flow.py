import math

import torch
import torch.nn.functional as F
from torch import nn


class ContinuousDoseEmbedding(nn.Module):
    """Fourier features with useful frequency coverage on the normalized dose axis."""

    def __init__(self, dim: int, max_frequency: float = 16.0) -> None:
        super().__init__()
        self.dim = int(dim)
        half = max(1, self.dim // 2)
        frequencies = torch.logspace(
            0.0,
            math.log10(float(max_frequency)),
            steps=half,
        )
        self.register_buffer("frequencies", 2.0 * math.pi * frequencies, persistent=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = value.float().view(-1, 1)
        phase = value * self.frequencies.view(1, -1)
        embedding = torch.cat([torch.sin(phase), torch.cos(phase)], dim=1)
        if embedding.shape[1] > self.dim:
            embedding = embedding[:, : self.dim]
        elif embedding.shape[1] < self.dim:
            embedding = F.pad(embedding, (0, self.dim - embedding.shape[1]))
        return embedding
