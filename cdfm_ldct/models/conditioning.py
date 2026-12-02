from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)
        half = self.dim // 2
        frequencies = (
            torch.exp(torch.linspace(0, math.log(10000.0), half) * -1.0)
            if half > 0
            else torch.empty(0, dtype=torch.float32)
        )
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = value.float().view(-1, 1)
        half = self.dim // 2
        if half == 0:
            return value
        emb = value * self.frequencies.view(1, -1)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if emb.shape[1] < self.dim:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=1)
        return emb


class ConditionEmbedding(nn.Module):
    def __init__(
        self,
        num_regions: int,
        region_embed_dim: int,
        time_embed_dim: int,
        cond_dim: int,
    ) -> None:
        super().__init__()
        self.region = nn.Embedding(num_regions, region_embed_dim)
        self.time = SinusoidalEmbedding(time_embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(region_embed_dim + time_embed_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

    def forward(self, s: torch.Tensor, region_id: torch.Tensor) -> torch.Tensor:
        region_id = region_id.long().view(-1)
        return self.mlp(torch.cat([self.time(s), self.region(region_id)], dim=1))
