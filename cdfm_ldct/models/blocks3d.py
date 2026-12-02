from __future__ import annotations

import torch
from torch import nn


def _groups(channels: int) -> int:
    for group in (8, 4, 2):
        if channels % group == 0:
            return group
    return 1


class FiLMResBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, cond_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(in_channels), in_channels)
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(_groups(out_channels), out_channels)
        self.dropout = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
        self.cond = nn.Linear(cond_dim, out_channels * 2)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv3d(in_channels, out_channels, kernel_size=1)
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        gamma, beta = self.cond(cond).chunk(2, dim=1)
        shape = (gamma.shape[0], gamma.shape[1], 1, 1, 1)
        h = self.norm2(h) * (1.0 + gamma.view(shape)) + beta.view(shape)
        h = self.conv2(self.dropout(self.act(h)))
        return h + self.skip(x)
