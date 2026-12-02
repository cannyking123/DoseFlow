from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from cdfm_ldct.models.blocks3d import FiLMResBlock3D, _groups
from cdfm_ldct.models.unet3d_velocity import DoseFlowUNet3D


def _zero_residual_branch(block: FiLMResBlock3D) -> None:
    """Make an added residual block an exact identity at initialization."""

    nn.init.zeros_(block.conv2.weight)
    nn.init.zeros_(block.conv2.bias)


class ZeroGlobalContext3D(nn.Module):
    """Attention pooling over the bottleneck patch, initialized as identity."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(8, int(channels) // max(1, int(reduction)))
        self.norm = nn.GroupNorm(_groups(int(channels)), int(channels))
        self.attention = nn.Conv3d(int(channels), 1, kernel_size=1)
        self.transform = nn.Sequential(
            nn.Conv3d(int(channels), hidden, kernel_size=1),
            nn.SiLU(),
            nn.Conv3d(hidden, int(channels), kernel_size=1),
        )
        nn.init.zeros_(self.transform[-1].weight)
        nn.init.zeros_(self.transform[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = self.norm(x)
        batch, channels = normalized.shape[:2]
        weights = self.attention(normalized).flatten(2).softmax(dim=-1)
        values = normalized.flatten(2)
        context = torch.bmm(values, weights.transpose(1, 2)).view(
            batch, channels, 1, 1, 1
        )
        update = self.transform(context)
        return x + update


class A2GlobalContextDoseFlowUNet3D(DoseFlowUNet3D):
    """DoseFlow velocity network with low-resolution global context.

    Added branches are zero initialized to preserve the warm-start velocity field.
    """

    _new_parameter_prefixes = (
        "enc_extra_blocks.",
        "bottleneck_extra_blocks.",
        "up_extra_blocks.",
        "global_context.",
    )

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        channel_mults: Sequence[int] = (1, 2, 4, 8),
        num_res_blocks: int = 2,
        num_regions: int = 2,
        region_embed_dim: int = 16,
        time_embed_dim: int = 32,
        cond_dim: int = 64,
        dropout: float = 0.0,
        global_context_reduction: int = 4,
        backbone_lr_scale: float = 1.0,
        new_module_lr_scale: float = 2.0,
        backbone_freeze_steps: int = 0,
        **kwargs: object,
    ) -> None:
        if int(num_res_blocks) < 2:
            raise ValueError("DoseFlow num_res_blocks must be at least 2.")
        if not math.isfinite(float(backbone_lr_scale)) or float(backbone_lr_scale) <= 0:
            raise ValueError("backbone_lr_scale must be finite and positive.")
        if not math.isfinite(float(new_module_lr_scale)) or float(new_module_lr_scale) <= 0:
            raise ValueError("new_module_lr_scale must be finite and positive.")
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            channel_mults=channel_mults,
            num_regions=num_regions,
            region_embed_dim=region_embed_dim,
            time_embed_dim=time_embed_dim,
            cond_dim=cond_dim,
            dropout=dropout,
            **kwargs,
        )
        self.backbone_lr_scale = float(backbone_lr_scale)
        self.new_module_lr_scale = float(new_module_lr_scale)
        self.backbone_freeze_steps = max(0, int(backbone_freeze_steps))
        extra_count = int(num_res_blocks) - 1

        self.enc_extra_blocks = nn.ModuleList(
            [
                nn.ModuleList(
                    [FiLMResBlock3D(ch, ch, cond_dim, dropout) for _ in range(extra_count)]
                )
                for ch in self.channels
            ]
        )
        self.bottleneck_extra_blocks = nn.ModuleList(
            [
                FiLMResBlock3D(self.channels[-1], self.channels[-1], cond_dim, dropout)
                for _ in range(extra_count)
            ]
        )
        decoder_channels = [
            self.channels[index] for index in reversed(range(len(self.channels) - 1))
        ]
        self.up_extra_blocks = nn.ModuleList(
            [
                nn.ModuleList(
                    [FiLMResBlock3D(ch, ch, cond_dim, dropout) for _ in range(extra_count)]
                )
                for ch in decoder_channels
            ]
        )
        self.global_context = ZeroGlobalContext3D(
            self.channels[-1], reduction=int(global_context_reduction)
        )
        for collection in (
            self.enc_extra_blocks,
            self.bottleneck_extra_blocks,
            self.up_extra_blocks,
        ):
            for block in collection.modules():
                if isinstance(block, FiLMResBlock3D):
                    _zero_residual_branch(block)

    def _run_film_sequence(
        self,
        blocks: nn.ModuleList,
        x: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        for block in blocks:
            x = block(x, condition)
        return x

    def _adapt_encoder(
        self,
        index: int,
        feature: torch.Tensor,
        context: Optional[Dict[str, object]],
    ) -> torch.Tensor:
        return feature

    def _forward_impl(
        self,
        x: torch.Tensor,
        s: torch.Tensor,
        region_id: torch.Tensor,
        context: Optional[Dict[str, object]] = None,
    ) -> torch.Tensor:
        condition = self.condition(s, region_id)
        state = self.in_conv(x)
        skips = []
        for index, (base_block, extra_blocks) in enumerate(
            zip(self.enc_blocks, self.enc_extra_blocks)
        ):
            state = base_block(state, condition)
            state = self._run_film_sequence(extra_blocks, state, condition)
            state = self._adapt_encoder(index, state, context)
            skips.append(state)
            if index < len(self.downs):
                state = self.downs[index](state)

        state = self.bottleneck(state, condition)
        state = self._run_film_sequence(
            self.bottleneck_extra_blocks, state, condition
        )
        state = self.global_context(state)
        skips.pop()

        for base_block, extra_blocks in zip(self.up_blocks, self.up_extra_blocks):
            skip = skips.pop()
            state = F.interpolate(
                state,
                size=skip.shape[-3:],
                mode="trilinear",
                align_corners=False,
            )
            state = torch.cat([state, skip], dim=1)
            state = base_block(state, condition)
            state = self._run_film_sequence(extra_blocks, state, condition)
        return self.out_conv(F.silu(self.out_norm(state)))

    def forward(
        self,
        x: torch.Tensor,
        s: torch.Tensor,
        region_id: torch.Tensor,
    ) -> torch.Tensor:
        return self._forward_impl(x, s, region_id)

    def _new_modules(self) -> Sequence[nn.Module]:
        return (
            self.enc_extra_blocks,
            self.bottleneck_extra_blocks,
            self.up_extra_blocks,
            self.global_context,
        )

    def training_parameter_groups(self) -> List[Dict[str, object]]:
        new_ids = {
            id(parameter)
            for module in self._new_modules()
            for parameter in module.parameters()
        }
        backbone = [
            parameter for parameter in self.parameters() if id(parameter) not in new_ids
        ]
        additions = [
            parameter for parameter in self.parameters() if id(parameter) in new_ids
        ]
        return [
            {
                "name": "a2_backbone",
                "params": backbone,
                "lr_scale": self.backbone_lr_scale,
                "freeze_until": self.backbone_freeze_steps,
            },
            {
                "name": "enhanced_modules",
                "params": additions,
                "lr_scale": self.new_module_lr_scale,
                "freeze_until": 0,
            },
        ]

    def validate_initialization_keys(
        self,
        missing_keys: Sequence[str],
        unexpected_keys: Sequence[str],
    ) -> None:
        invalid_missing = [
            key
            for key in missing_keys
            if not key.startswith(self._new_parameter_prefixes)
        ]
        if invalid_missing or unexpected_keys:
            raise ValueError(
                "Initialization is incompatible with the enhanced backbone: "
                f"invalid_missing={invalid_missing}, unexpected={list(unexpected_keys)}."
            )
