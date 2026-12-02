from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from cdfm_ldct.models.blocks3d import _groups
from cdfm_ldct.models.enhanced_continuous_flow import (
    A2GlobalContextDoseFlowUNet3D,
)
from cdfm_ldct.models.source_conditioned_flow import ContinuousDoseEmbedding



class _PrivilegedEncoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, downsample: bool) -> None:
        super().__init__()
        stride = 2 if downsample else 1
        self.conv = nn.Conv3d(
            int(in_channels),
            int(out_channels),
            kernel_size=3,
            stride=stride,
            padding=1,
        )
        self.norm = nn.GroupNorm(_groups(int(out_channels)), int(out_channels))
        self.refine = nn.Conv3d(
            int(out_channels), int(out_channels), kernel_size=3, padding=1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.norm(self.conv(x)))
        return x + self.refine(F.silu(self.norm(x)))


class PrivilegedMultiDoseFlowUNet3D(A2GlobalContextDoseFlowUNet3D):
    """DoseFlow-M: conditional 3D velocity field with aligned auxiliary CTs."""

    def __init__(
        self,
        privileged_dose_min: float = 0.1,
        privileged_dose_embed_dim: int = 32,
        privileged_attention_hidden_dim: int = 64,
        **kwargs: object,
    ) -> None:
        if not 0.0 < float(privileged_dose_min) < 1.0:
            raise ValueError("privileged_dose_min must be in (0, 1).")
        if int(privileged_dose_embed_dim) <= 0:
            raise ValueError("privileged_dose_embed_dim must be positive.")
        if int(privileged_attention_hidden_dim) <= 0:
            raise ValueError("privileged_attention_hidden_dim must be positive.")
        super().__init__(**kwargs)
        self.privileged_dose_min = float(privileged_dose_min)
        embed_dim = int(privileged_dose_embed_dim)
        hidden_dim = int(privileged_attention_hidden_dim)

        encoder = []
        for index, channels in enumerate(self.channels):
            encoder.append(
                _PrivilegedEncoderBlock(
                    1 if index == 0 else self.channels[index - 1],
                    channels,
                    downsample=index > 0,
                )
            )
        self.privileged_encoder = nn.ModuleList(encoder)
        self.privileged_dose_embedding = ContinuousDoseEmbedding(embed_dim)
        self.privileged_attention = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(channels + embed_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, 1),
                )
                for channels in self.channels
            ]
        )
        self.privileged_projections = nn.ModuleList(
            [nn.Conv3d(channels, channels, kernel_size=1) for channels in self.channels]
        )
        for projection in self.privileged_projections:
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

    def _dose_coordinate(self, doses: torch.Tensor) -> torch.Tensor:
        doses = doses.float().clamp_min(1e-8)
        return torch.log(doses) / math.log(self.privileged_dose_min)

    def encode_privileged(
        self,
        images: torch.Tensor,
        doses: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        if images.ndim != 6:
            raise ValueError(
                "privileged_images must have shape [B,K,C,D,H,W], got "
                f"{tuple(images.shape)}."
            )
        batch, count, channels = images.shape[:3]
        if channels != 1 or count < 1:
            raise ValueError("Expected at least one single-channel auxiliary volume.")
        doses = doses.to(device=images.device, dtype=torch.float32)
        if doses.ndim == 1:
            doses = doses.view(1, -1).expand(batch, -1)
        if doses.shape != (batch, count):
            raise ValueError(
                f"privileged_doses shape {tuple(doses.shape)} does not match "
                f"privileged_images batch/dose shape {(batch, count)}."
            )
        if not bool(((doses > 0.0) & (doses < 1.0)).all().item()):
            raise ValueError(
                "Auxiliary inputs must contain low-dose scans only; "
                "all privileged doses must be in (0, 1)."
            )

        state = images.reshape(batch * count, *images.shape[2:])
        dose_embedding = self.privileged_dose_embedding(
            self._dose_coordinate(doses).reshape(-1)
        ).to(dtype=state.dtype)
        fused_features = []
        for block, attention, projection in zip(
            self.privileged_encoder,
            self.privileged_attention,
            self.privileged_projections,
        ):
            state = block(state)
            pooled = state.mean(dim=(-3, -2, -1))
            logits = attention(
                torch.cat(
                    [pooled, dose_embedding.to(dtype=pooled.dtype)],
                    dim=1,
                )
            )
            logits = logits.view(batch, count)
            weights = logits.softmax(dim=1)
            spatial = state.shape[2:]
            per_dose = state.view(batch, count, state.shape[1], *spatial)
            fused = (
                per_dose
                * weights.view(batch, count, 1, 1, 1, 1).to(dtype=state.dtype)
            ).sum(dim=1)
            fused_features.append(projection(fused))
        return tuple(fused_features)

    def precompute_privileged_conditioning(
        self, images: torch.Tensor, doses: torch.Tensor,
    ) -> Dict[str, tuple[torch.Tensor, ...]]:
        return {"privileged_features": self.encode_privileged(images, doses)}

    def _adapt_encoder(
        self,
        index: int,
        feature: torch.Tensor,
        context: Optional[Dict[str, object]],
    ) -> torch.Tensor:
        if context is None or "privileged_features" not in context:
            raise ValueError("DoseFlow-M requires auxiliary conditioning.")
        features = context["privileged_features"]
        if not isinstance(features, (tuple, list)) or len(features) != len(self.channels):
            raise ValueError("privileged_features must contain one tensor per encoder level.")
        update = features[index]
        if not torch.is_tensor(update) or update.shape != feature.shape:
            raise ValueError(
                f"Privileged feature level {index} shape mismatch: expected "
                f"{tuple(feature.shape)}, got {getattr(update, 'shape', None)}."
            )
        return feature + update.to(device=feature.device, dtype=feature.dtype)

    def forward(
        self,
        x: torch.Tensor,
        s: torch.Tensor,
        region_id: torch.Tensor,
        *,
        privileged_features: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        return self._forward_impl(x, s, region_id, {"privileged_features": tuple(privileged_features)})

    def _new_modules(self) -> Sequence[nn.Module]:
        return (
            self.privileged_encoder,
            self.privileged_dose_embedding,
            self.privileged_attention,
            self.privileged_projections,
        )
