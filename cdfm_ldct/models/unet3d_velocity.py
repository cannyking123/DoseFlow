from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from cdfm_ldct.models.blocks3d import FiLMResBlock3D, _groups
from cdfm_ldct.models.conditioning import ConditionEmbedding


class DoseFlowUNet3D(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        channel_mults: Sequence[int] = (1, 2, 4, 8),
        num_regions: int = 2,
        region_embed_dim: int = 16,
        time_embed_dim: int = 32,
        cond_dim: int = 64,
        dropout: float = 0.0,
        **_: object,
    ) -> None:
        super().__init__()
        channels = [base_channels * int(mult) for mult in channel_mults]
        if not channels:
            raise ValueError("channel_mults must contain at least one value.")
        self.channels = channels
        self.condition = ConditionEmbedding(num_regions, region_embed_dim, time_embed_dim, cond_dim)
        self.in_conv = nn.Conv3d(in_channels, channels[0], kernel_size=3, padding=1)
        self.enc_blocks = nn.ModuleList(
            [FiLMResBlock3D(ch, ch, cond_dim, dropout) for ch in channels]
        )
        self.downs = nn.ModuleList(
            [
                nn.Conv3d(channels[i], channels[i + 1], kernel_size=3, stride=2, padding=1)
                for i in range(len(channels) - 1)
            ]
        )
        self.bottleneck = FiLMResBlock3D(channels[-1], channels[-1], cond_dim, dropout)
        self.up_blocks = nn.ModuleList(
            [
                FiLMResBlock3D(channels[i + 1] + channels[i], channels[i], cond_dim, dropout)
                for i in reversed(range(len(channels) - 1))
            ]
        )
        self.out_norm = nn.GroupNorm(_groups(channels[0]), channels[0])
        self.out_conv = nn.Conv3d(channels[0], out_channels, kernel_size=3, padding=1)

    def _forward_with_features(
        self,
        x: torch.Tensor,
        s: torch.Tensor,
        region_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cond = self.condition(s, region_id)
        h = self.in_conv(x)
        skips = []
        for idx, block in enumerate(self.enc_blocks):
            h = block(h, cond)
            skips.append(h)
            if idx < len(self.downs):
                h = self.downs[idx](h)
        h = self.bottleneck(h, cond)
        bottleneck = h
        if skips:
            skips.pop()
        for block in self.up_blocks:
            skip = skips.pop()
            h = F.interpolate(h, size=skip.shape[-3:], mode="trilinear", align_corners=False)
            h = torch.cat([h, skip], dim=1)
            h = block(h, cond)
        velocity = self.out_conv(F.silu(self.out_norm(h)))
        return velocity, h, bottleneck

    def forward(self, x: torch.Tensor, s: torch.Tensor, region_id: torch.Tensor) -> torch.Tensor:
        velocity, _, _ = self._forward_with_features(x, s, region_id)
        return velocity
