from __future__ import annotations

import math
from typing import List, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from cdfm_ldct.models.blocks3d import FiLMResBlock3D, _groups
from cdfm_ldct.models.conditioning import SinusoidalEmbedding


def _view_as_volume(value: torch.Tensor, channels: int | None = None) -> torch.Tensor:
    if channels is None:
        return value.view(value.shape[0], *([1] * 4))
    return value.view(value.shape[0], channels, 1, 1, 1)


def _safe_velocity_from_denoised(x: torch.Tensor, s: torch.Tensor, denoised: torch.Tensor) -> torch.Tensor:
    denom = (-s).float().view(s.shape[0], 1, 1, 1, 1)
    near_zero = denom.abs() < 1.0e-4
    denom = torch.where(near_zero, denom.sign().clamp(max=-1.0) * 1.0e-4, denom)
    velocity = (denoised - x) / denom
    return torch.where(_view_as_volume(near_zero.float()) > 0, torch.zeros_like(velocity), velocity)


class DirectDenoiserMixin:
    """Expose direct denoisers as velocity fields for the existing solver API."""

    direct_inference = True

    def denoise(self, x: torch.Tensor, s: torch.Tensor, region_id: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor, s: torch.Tensor, region_id: torch.Tensor) -> torch.Tensor:
        return _safe_velocity_from_denoised(x, s, self.denoise(x, s, region_id))


class REDCNN3D(DirectDenoiserMixin, nn.Module):
    """RED-CNN topology applied slice-wise to 3D LDCT volumes."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        features: int = 96,
        depth: int = 5,
        kernel_size: int = 5,
        residual: bool = True,
        final_relu: bool = False,
        **_: object,
    ) -> None:
        super().__init__()
        if depth != 5:
            raise ValueError("REDCNN3D follows the original RED-CNN topology and requires depth=5.")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("REDCNN3D kernel_size must be a positive odd integer.")
        if residual and in_channels != out_channels:
            raise ValueError("REDCNN3D residual input shortcut requires in_channels == out_channels.")
        self.residual = bool(residual)
        self.final_relu = bool(final_relu)
        kernel = (1, kernel_size, kernel_size)
        self.conv1 = nn.Conv3d(in_channels, features, kernel_size=kernel, padding=0)
        self.conv2 = nn.Conv3d(features, features, kernel_size=kernel, padding=0)
        self.conv3 = nn.Conv3d(features, features, kernel_size=kernel, padding=0)
        self.conv4 = nn.Conv3d(features, features, kernel_size=kernel, padding=0)
        self.conv5 = nn.Conv3d(features, features, kernel_size=kernel, padding=0)
        self.tconv1 = nn.ConvTranspose3d(features, features, kernel_size=kernel, padding=0)
        self.tconv2 = nn.ConvTranspose3d(features, features, kernel_size=kernel, padding=0)
        self.tconv3 = nn.ConvTranspose3d(features, features, kernel_size=kernel, padding=0)
        self.tconv4 = nn.ConvTranspose3d(features, features, kernel_size=kernel, padding=0)
        self.tconv5 = nn.ConvTranspose3d(features, out_channels, kernel_size=kernel, padding=0)

    def denoise(self, x: torch.Tensor, s: torch.Tensor, region_id: torch.Tensor) -> torch.Tensor:
        del s, region_id
        residual_1 = x
        h = F.relu(self.conv1(x))
        h = F.relu(self.conv2(h))
        residual_2 = h
        h = F.relu(self.conv3(h))
        h = F.relu(self.conv4(h))
        residual_3 = h
        h = F.relu(self.conv5(h))
        h = self.tconv1(h)
        h = h + residual_3
        h = self.tconv2(F.relu(h))
        h = self.tconv3(F.relu(h))
        h = h + residual_2
        h = self.tconv4(F.relu(h))
        h = self.tconv5(F.relu(h))
        if self.residual:
            h = h + residual_1
        return F.relu(h) if self.final_relu else h


class PDFREDCNN3D(REDCNN3D):
    """Dose-only 3D approximation of parameter-dependent RED-CNN."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        features: int = 96,
        depth: int = 5,
        dose_embed_dim: int = 32,
        residual: bool = True,
        **kwargs: object,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            features=features,
            depth=depth,
            residual=residual,
            **kwargs,
        )
        hidden = features * 2
        self.beta_embed = nn.Sequential(
            SinusoidalEmbedding(dose_embed_dim),
            nn.Linear(dose_embed_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, features),
        )
        self.gamma_embed = nn.Sequential(
            SinusoidalEmbedding(dose_embed_dim),
            nn.Linear(dose_embed_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, features),
        )
        nn.init.zeros_(self.beta_embed[-1].weight)
        nn.init.ones_(self.beta_embed[-1].bias)
        nn.init.zeros_(self.gamma_embed[-1].weight)
        nn.init.zeros_(self.gamma_embed[-1].bias)

    def _modulate(self, h: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        beta = self.beta_embed(s)
        gamma = self.gamma_embed(s)
        return h * _view_as_volume(beta, beta.shape[1]) + _view_as_volume(gamma, gamma.shape[1])

    def denoise(self, x: torch.Tensor, s: torch.Tensor, region_id: torch.Tensor) -> torch.Tensor:
        del region_id
        residual_1 = x
        h = F.relu(self._modulate(self.conv1(x), s))
        h = F.relu(self._modulate(self.conv2(h), s))
        residual_2 = h
        h = F.relu(self._modulate(self.conv3(h), s))
        h = F.relu(self._modulate(self.conv4(h), s))
        residual_3 = h
        h = F.relu(self._modulate(self.conv5(h), s))
        h = self._modulate(self.tconv1(h), s)
        h = h + residual_3
        h = self._modulate(self.tconv2(F.relu(h)), s)
        h = self._modulate(self.tconv3(F.relu(h)), s)
        h = h + residual_2
        h = self._modulate(self.tconv4(F.relu(h)), s)
        h = self.tconv5(F.relu(h))
        if self.residual:
            h = h + residual_1
        return F.relu(h) if self.final_relu else h


class BiasFreeLayerNorm2D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.var(dim=1, keepdim=True, unbiased=False)
        return x * torch.rsqrt(var + 1.0e-5) * self.weight.view(1, -1, 1, 1)


class WithBiasLayerNorm2D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        x = (x - mean) * torch.rsqrt(var + 1.0e-5)
        return x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class RestormerLayerNorm2D(nn.Module):
    def __init__(self, channels: int, layer_norm_type: str = "WithBias") -> None:
        super().__init__()
        if layer_norm_type == "BiasFree":
            self.body = BiasFreeLayerNorm2D(channels)
        elif layer_norm_type == "WithBias":
            self.body = WithBiasLayerNorm2D(channels)
        else:
            raise ValueError("layer_norm_type must be 'WithBias' or 'BiasFree'.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class RestormerFeedForward2D(nn.Module):
    def __init__(self, channels: int, expansion: float = 2.66, bias: bool = False) -> None:
        super().__init__()
        hidden = int(channels * expansion)
        self.project_in = nn.Conv2d(channels, hidden * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, kernel_size=3, padding=1, groups=hidden * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden, channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class RestormerAttention2D(nn.Module):
    def __init__(self, channels: int, heads: int = 4, bias: bool = False) -> None:
        super().__init__()
        if channels % heads != 0:
            raise ValueError(f"channels={channels} must be divisible by heads={heads}.")
        self.heads = int(heads)
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            channels * 3,
            channels * 3,
            kernel_size=3,
            padding=1,
            groups=channels * 3,
            bias=bias,
        )
        self.project_out = nn.Conv2d(channels, channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)
        head_dim = c // self.heads
        q = q.reshape(b, self.heads, head_dim, h * w)
        k = k.reshape(b, self.heads, head_dim, h * w)
        v = v.reshape(b, self.heads, head_dim, h * w)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = torch.matmul(attn, v).reshape(b, c, h, w)
        return self.project_out(out)


class RestormerBlock2D(nn.Module):
    def __init__(
        self,
        channels: int,
        heads: int = 4,
        expansion: float = 2.66,
        bias: bool = False,
        layer_norm_type: str = "WithBias",
    ) -> None:
        super().__init__()
        self.norm1 = RestormerLayerNorm2D(channels, layer_norm_type)
        self.attn = RestormerAttention2D(channels, heads=heads, bias=bias)
        self.norm2 = RestormerLayerNorm2D(channels, layer_norm_type)
        self.ffn = RestormerFeedForward2D(channels, expansion=expansion, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class OverlapPatchEmbed2D(nn.Module):
    def __init__(self, in_channels: int = 3, embed_dim: int = 48, bias: bool = False) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=3, padding=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class RestormerDownsample2D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1, bias=False),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class RestormerUpsample2D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels * 2, kernel_size=3, padding=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class Restormer2D(nn.Module):
    """Official Restormer architecture from swz30/Restormer."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        dim: int = 48,
        num_blocks: Sequence[int] = (4, 6, 6, 8),
        num_refinement_blocks: int = 4,
        heads: Sequence[int] = (1, 2, 4, 8),
        ffn_expansion_factor: float = 2.66,
        bias: bool = False,
        layer_norm_type: str = "WithBias",
        dual_pixel_task: bool = False,
    ) -> None:
        super().__init__()
        if len(num_blocks) != 4 or len(heads) != 4:
            raise ValueError("Restormer2D requires four num_blocks and four heads entries.")
        self.dual_pixel_task = bool(dual_pixel_task)
        self.patch_embed = OverlapPatchEmbed2D(in_channels, dim, bias=bias)
        self.encoder_level1 = nn.Sequential(
            *[
                RestormerBlock2D(dim, heads[0], ffn_expansion_factor, bias, layer_norm_type)
                for _ in range(int(num_blocks[0]))
            ]
        )
        self.down1_2 = RestormerDownsample2D(dim)
        self.encoder_level2 = nn.Sequential(
            *[
                RestormerBlock2D(dim * 2, heads[1], ffn_expansion_factor, bias, layer_norm_type)
                for _ in range(int(num_blocks[1]))
            ]
        )
        self.down2_3 = RestormerDownsample2D(dim * 2)
        self.encoder_level3 = nn.Sequential(
            *[
                RestormerBlock2D(dim * 4, heads[2], ffn_expansion_factor, bias, layer_norm_type)
                for _ in range(int(num_blocks[2]))
            ]
        )
        self.down3_4 = RestormerDownsample2D(dim * 4)
        self.latent = nn.Sequential(
            *[
                RestormerBlock2D(dim * 8, heads[3], ffn_expansion_factor, bias, layer_norm_type)
                for _ in range(int(num_blocks[3]))
            ]
        )
        self.up4_3 = RestormerUpsample2D(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, kernel_size=1, bias=bias)
        self.decoder_level3 = nn.Sequential(
            *[
                RestormerBlock2D(dim * 4, heads[2], ffn_expansion_factor, bias, layer_norm_type)
                for _ in range(int(num_blocks[2]))
            ]
        )
        self.up3_2 = RestormerUpsample2D(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=bias)
        self.decoder_level2 = nn.Sequential(
            *[
                RestormerBlock2D(dim * 2, heads[1], ffn_expansion_factor, bias, layer_norm_type)
                for _ in range(int(num_blocks[1]))
            ]
        )
        self.up2_1 = RestormerUpsample2D(dim * 2)
        self.decoder_level1 = nn.Sequential(
            *[
                RestormerBlock2D(dim * 2, heads[0], ffn_expansion_factor, bias, layer_norm_type)
                for _ in range(int(num_blocks[0]))
            ]
        )
        self.refinement = nn.Sequential(
            *[
                RestormerBlock2D(dim * 2, heads[0], ffn_expansion_factor, bias, layer_norm_type)
                for _ in range(int(num_refinement_blocks))
            ]
        )
        if self.dual_pixel_task:
            self.skip_conv = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=bias)
        self.output = nn.Conv2d(dim * 2, out_channels, kernel_size=3, padding=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc1_in = self.patch_embed(x)
        enc1_out = self.encoder_level1(enc1_in)
        enc2_in = self.down1_2(enc1_out)
        enc2_out = self.encoder_level2(enc2_in)
        enc3_in = self.down2_3(enc2_out)
        enc3_out = self.encoder_level3(enc3_in)
        enc4_in = self.down3_4(enc3_out)
        latent = self.latent(enc4_in)

        dec3_in = self.up4_3(latent)
        dec3_in = torch.cat([dec3_in, enc3_out], dim=1)
        dec3_in = self.reduce_chan_level3(dec3_in)
        dec3_out = self.decoder_level3(dec3_in)
        dec2_in = self.up3_2(dec3_out)
        dec2_in = torch.cat([dec2_in, enc2_out], dim=1)
        dec2_in = self.reduce_chan_level2(dec2_in)
        dec2_out = self.decoder_level2(dec2_in)
        dec1_in = self.up2_1(dec2_out)
        dec1_in = torch.cat([dec1_in, enc1_out], dim=1)
        dec1_out = self.decoder_level1(dec1_in)
        dec1_out = self.refinement(dec1_out)
        if self.dual_pixel_task:
            dec1_out = dec1_out + self.skip_conv(enc1_in)
            return self.output(dec1_out)
        return self.output(dec1_out) + x


class Restormer3D(DirectDenoiserMixin, nn.Module):
    """Official 2D Restormer applied slice-wise to 3D LDCT volumes."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        dim: int = 48,
        num_blocks: Sequence[int] = (4, 6, 6, 8),
        num_refinement_blocks: int = 4,
        heads: Sequence[int] = (1, 2, 4, 8),
        ffn_expansion_factor: float = 2.66,
        bias: bool = False,
        layer_norm_type: str = "WithBias",
        dual_pixel_task: bool = False,
        pad_to_multiple: int = 8,
        slice_batch_size: int = 0,
        # Backward-compatible aliases from the previous compact 3D approximation.
        base_channels: int | None = None,
        channel_mults: Sequence[int] | None = None,
        blocks_per_level: int | None = None,
        expansion: float | None = None,
        residual: bool | None = None,
        **_: object,
    ) -> None:
        del channel_mults, blocks_per_level, residual
        super().__init__()
        if base_channels is not None:
            dim = int(base_channels)
        if expansion is not None:
            ffn_expansion_factor = float(expansion)
        self.pad_to_multiple = int(pad_to_multiple)
        if self.pad_to_multiple <= 0:
            raise ValueError("pad_to_multiple must be positive.")
        self.slice_batch_size = int(slice_batch_size)
        if self.slice_batch_size < 0:
            raise ValueError("slice_batch_size must be non-negative.")
        self.net2d = Restormer2D(
            in_channels=in_channels,
            out_channels=out_channels,
            dim=dim,
            num_blocks=num_blocks,
            num_refinement_blocks=num_refinement_blocks,
            heads=heads,
            ffn_expansion_factor=ffn_expansion_factor,
            bias=bias,
            layer_norm_type=layer_norm_type,
            dual_pixel_task=dual_pixel_task,
        )

    def _pad_2d(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        h, w = x.shape[-2:]
        pad_h = (self.pad_to_multiple - h % self.pad_to_multiple) % self.pad_to_multiple
        pad_w = (self.pad_to_multiple - w % self.pad_to_multiple) % self.pad_to_multiple
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        return x, pad_h, pad_w

    @staticmethod
    def _crop_2d(x: torch.Tensor, pad_h: int, pad_w: int) -> torch.Tensor:
        if pad_h:
            x = x[..., :-pad_h, :]
        if pad_w:
            x = x[..., :-pad_w]
        return x

    def denoise(self, x: torch.Tensor, s: torch.Tensor, region_id: torch.Tensor) -> torch.Tensor:
        del s, region_id
        b, c, d, h, w = x.shape
        slices = x.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)
        slices, pad_h, pad_w = self._pad_2d(slices)
        if self.slice_batch_size > 0 and slices.shape[0] > self.slice_batch_size:
            out = torch.cat(
                [self.net2d(chunk) for chunk in slices.split(self.slice_batch_size, dim=0)],
                dim=0,
            )
        else:
            out = self.net2d(slices)
        out = self._crop_2d(out, pad_h, pad_w)
        out_channels = out.shape[1]
        return out.reshape(b, d, out_channels, h, w).permute(0, 2, 1, 3, 4).contiguous()


def _four_ints(values: Sequence[int] | int, name: str) -> tuple[int, int, int, int]:
    if isinstance(values, int):
        value = int(values)
        return value, value, value, value
    values = tuple(int(value) for value in values)
    if len(values) != 4:
        raise ValueError(f"{name} must contain exactly four entries.")
    return values  # type: ignore[return-value]


class AMIRMlp(nn.Module):
    """MLP expert used by the official AMIR sparse MoE router."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        out_features = int(out_features or in_features)
        hidden_features = int(hidden_features or in_features)
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


class AMIRSparseDispatcher:
    """Sparse token dispatcher from the official AMIR MoE implementation."""

    def __init__(self, num_experts: int, gates: torch.Tensor) -> None:
        self._gates = gates
        self._num_experts = int(num_experts)
        nonzero = torch.nonzero(gates)
        sorted_experts, index_sorted_experts = nonzero.sort(0)
        _, self._expert_index = sorted_experts.split(1, dim=1)
        self._batch_index = nonzero[index_sorted_experts[:, 1], 0]
        self._part_sizes = (gates > 0).sum(0).tolist()
        gates_exp = gates[self._batch_index.flatten()]
        self._nonzero_gates = torch.gather(gates_exp, 1, self._expert_index)

    def dispatch(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x_exp = x[self._batch_index].squeeze(1)
        return torch.split(x_exp, self._part_sizes, dim=0)

    def combine(self, expert_outputs: Sequence[torch.Tensor], multiply_by_gates: bool = True) -> torch.Tensor:
        stitched = torch.cat(list(expert_outputs), dim=0).exp()
        if multiply_by_gates:
            stitched = stitched.mul(self._nonzero_gates)
        combined = torch.zeros(
            self._gates.size(0),
            expert_outputs[-1].size(1),
            device=stitched.device,
            dtype=torch.float32,
        )
        combined = combined.index_add(0, self._batch_index, stitched.float())
        combined = torch.where(combined == 0, torch.full_like(combined, torch.finfo(combined.dtype).eps), combined)
        return combined.log()

    def expert_to_gates(self) -> tuple[torch.Tensor, ...]:
        return torch.split(self._nonzero_gates, self._part_sizes, dim=0)


class AMIRMoE(nn.Module):
    """Official AMIR sparsely gated MoE for spatial routing."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        mlp_ratio: float,
        num_experts: int = 4,
        noisy_gating: bool = True,
        use_experts: int = 2,
    ) -> None:
        super().__init__()
        self.noisy_gating = bool(noisy_gating)
        self.num_experts = int(num_experts)
        self.output_size = int(output_size)
        self.input_size = int(input_size)
        self.k = int(use_experts)
        if self.k > self.num_experts:
            raise ValueError("use_experts must be <= num_experts.")
        self.experts = nn.ModuleList(
            [
                AMIRMlp(input_size, hidden_features=int(input_size * mlp_ratio), out_features=output_size)
                for _ in range(self.num_experts)
            ]
        )
        self.w_gate = nn.Parameter(torch.randn(2 * input_size, self.num_experts), requires_grad=True)
        self.w_noise = nn.Parameter(torch.zeros(2 * input_size, self.num_experts), requires_grad=True)
        self.softplus = nn.Softplus()
        self.softmax = nn.Softmax(dim=1)
        self.register_buffer("mean", torch.tensor([0.0]))
        self.register_buffer("std", torch.tensor([1.0]))

    @staticmethod
    def _cv_squared(x: torch.Tensor) -> torch.Tensor:
        eps = 1.0e-10
        if x.shape[0] == 1:
            return x.new_zeros(())
        return x.float().var() / (x.float().mean().pow(2) + eps)

    @staticmethod
    def _gates_to_load(gates: torch.Tensor) -> torch.Tensor:
        return (gates > 0).sum(0)

    def _prob_in_top_k(
        self,
        clean_values: torch.Tensor,
        noisy_values: torch.Tensor,
        noise_stddev: torch.Tensor,
        noisy_top_values: torch.Tensor,
    ) -> torch.Tensor:
        batch = clean_values.size(0)
        m = noisy_top_values.size(1)
        top_values_flat = noisy_top_values.flatten()
        threshold_positions_if_in = torch.arange(batch, device=clean_values.device) * m + self.k
        threshold_if_in = torch.gather(top_values_flat, 0, threshold_positions_if_in).unsqueeze(1)
        is_in = noisy_values > threshold_if_in
        threshold_positions_if_out = threshold_positions_if_in - 1
        threshold_if_out = torch.gather(top_values_flat, 0, threshold_positions_if_out).unsqueeze(1)
        normal = torch.distributions.Normal(self.mean, self.std)
        prob_if_in = normal.cdf((clean_values - threshold_if_in) / noise_stddev)
        prob_if_out = normal.cdf((clean_values - threshold_if_out) / noise_stddev)
        return torch.where(is_in, prob_if_in, prob_if_out)

    def noisy_top_k_gating(
        self,
        x: torch.Tensor,
        train: bool,
        noise_epsilon: float = 1.0e-2,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        clean_logits = x @ self.w_gate
        if self.noisy_gating and train:
            raw_noise_stddev = x @ self.w_noise
            noise_stddev = self.softplus(raw_noise_stddev) + noise_epsilon
            noisy_logits = clean_logits + torch.randn_like(clean_logits) * noise_stddev
            logits = noisy_logits
        else:
            noise_stddev = torch.zeros_like(clean_logits)
            noisy_logits = clean_logits
            logits = clean_logits
        top_logits, top_indices = logits.topk(min(self.k + 1, self.num_experts), dim=1)
        top_k_logits = top_logits[:, : self.k]
        top_k_indices = top_indices[:, : self.k]
        top_k_gates = self.softmax(top_k_logits)
        gates = torch.zeros_like(logits, requires_grad=True).scatter(
            1,
            top_k_indices,
            top_k_gates.to(dtype=logits.dtype),
        )
        if self.noisy_gating and self.k < self.num_experts and train:
            load = self._prob_in_top_k(clean_logits, noisy_logits, noise_stddev, top_logits).sum(0)
        else:
            load = self._gates_to_load(gates)
        return gates, load

    def forward(self, x: torch.Tensor, prompt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        prompt = prompt.unsqueeze(-1).unsqueeze(-1).expand_as(x)
        tokens = x.permute(0, 2, 3, 1).reshape(b * h * w, c)
        prompt_tokens = prompt.permute(0, 2, 3, 1).reshape(b * h * w, c)
        gates, load = self.noisy_top_k_gating(torch.cat([tokens, prompt_tokens], dim=1), self.training)
        importance = gates.sum(0)
        loss = self._cv_squared(importance) + self._cv_squared(load)
        dispatcher = AMIRSparseDispatcher(self.num_experts, gates)
        expert_inputs = dispatcher.dispatch(tokens)
        expert_outputs = [self.experts[idx](expert_inputs[idx]) for idx in range(self.num_experts)]
        out = dispatcher.combine(expert_outputs)
        return out.reshape(b, h, w, self.output_size).permute(0, 3, 1, 2).contiguous(), loss


class AMIRRIN(nn.Module):
    """Restoration Information Network prompt generator from official AMIR."""

    def __init__(self, in_channels: int, atom_num: int = 32, atom_dim: int = 256) -> None:
        super().__init__()
        hidden_dim = 64
        self.cond_net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=3),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=3),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(hidden_dim, 32, kernel_size=1),
        )
        self.last_out = nn.Linear(32, atom_num)
        self.act = nn.GELU()
        self.dictionary = nn.Parameter(torch.randn(atom_num, atom_dim), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.adaptive_avg_pool2d(self.cond_net(x), 1).flatten(1)
        logits = F.softmax(self.last_out(out), dim=-1)
        return self.act(logits @ self.dictionary)


class AMIRChannelRouting(nn.Module):
    def __init__(self, atom_dim: int, dim: int) -> None:
        super().__init__()
        self.fc = nn.Linear(atom_dim, dim)
        self.beta = nn.Parameter(torch.zeros(1, dim, 1, 1), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1), requires_grad=True)

    def forward(self, x: torch.Tensor, prompt: torch.Tensor) -> torch.Tensor:
        gating_factors = torch.sigmoid(self.fc(prompt)).unsqueeze(-1).unsqueeze(-1)
        return x + (x * self.gamma + self.beta) * gating_factors


class AMIRSpatialRouting(nn.Module):
    def __init__(self, atom_dim: int, dim: int, ffn_expansion_factor: float) -> None:
        super().__init__()
        self.fc = nn.Linear(atom_dim, dim)
        self.moe = AMIRMoE(dim, dim, mlp_ratio=ffn_expansion_factor, num_experts=4, noisy_gating=True, use_experts=2)

    def forward(self, x: torch.Tensor, prompt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out, loss = self.moe(x, self.fc(prompt))
        return out + x, loss


class AMIR2D(nn.Module):
    """Official AMIR architecture from Yaziwel/All-In-One-Medical-Image-Restoration-via-Task-Adaptive-Routing."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        dim: int = 42,
        num_blocks: Sequence[int] | int = (5, 7, 7, 9),
        num_refinement_blocks: int = 4,
        heads: Sequence[int] | int = (1, 2, 4, 8),
        ffn_expansion_factor: float = 2.66,
        bias: bool = False,
        layer_norm_type: str = "WithBias",
        dual_pixel_task: bool = False,
    ) -> None:
        del dual_pixel_task
        super().__init__()
        num_blocks = _four_ints(num_blocks, "num_blocks")
        heads = _four_ints(heads, "heads")
        self.patch_embed = OverlapPatchEmbed2D(in_channels, dim, bias=bias)
        atom_dim = 256
        atom_num = 32
        self.dict_generator = AMIRRIN(in_channels=in_channels, atom_num=atom_num, atom_dim=atom_dim)
        self.spatial_routing_encoder_level1 = AMIRSpatialRouting(atom_dim, dim, ffn_expansion_factor)
        self.spatial_routing_encoder_level2 = AMIRSpatialRouting(atom_dim, dim * 2, ffn_expansion_factor)
        self.spatial_routing_encoder_level3 = AMIRSpatialRouting(atom_dim, dim * 4, ffn_expansion_factor)
        self.channel_routing_latent = AMIRChannelRouting(atom_dim, dim * 8)
        self.channel_routing_decoder_level3 = AMIRChannelRouting(atom_dim, dim * 4)
        self.channel_routing_decoder_level2 = AMIRChannelRouting(atom_dim, dim * 2)
        self.channel_routing_decoder_level1 = AMIRChannelRouting(atom_dim, dim * 2)
        self.encoder_level1 = nn.Sequential(
            *[
                RestormerBlock2D(dim, heads[0], ffn_expansion_factor, bias, layer_norm_type)
                for _ in range(num_blocks[0])
            ]
        )
        self.down1_2 = RestormerDownsample2D(dim)
        self.encoder_level2 = nn.Sequential(
            *[
                RestormerBlock2D(dim * 2, heads[1], ffn_expansion_factor, bias, layer_norm_type)
                for _ in range(num_blocks[1])
            ]
        )
        self.down2_3 = RestormerDownsample2D(dim * 2)
        self.encoder_level3 = nn.Sequential(
            *[
                RestormerBlock2D(dim * 4, heads[2], ffn_expansion_factor, bias, layer_norm_type)
                for _ in range(num_blocks[2])
            ]
        )
        self.down3_4 = RestormerDownsample2D(dim * 4)
        self.latent = nn.Sequential(
            *[
                RestormerBlock2D(dim * 8, heads[3], ffn_expansion_factor, bias, layer_norm_type)
                for _ in range(num_blocks[3])
            ]
        )
        self.up4_3 = RestormerUpsample2D(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, kernel_size=1, bias=bias)
        self.decoder_level3 = nn.Sequential(
            *[
                RestormerBlock2D(dim * 4, heads[2], ffn_expansion_factor, bias, layer_norm_type)
                for _ in range(num_blocks[2])
            ]
        )
        self.up3_2 = RestormerUpsample2D(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=bias)
        self.decoder_level2 = nn.Sequential(
            *[
                RestormerBlock2D(dim * 2, heads[1], ffn_expansion_factor, bias, layer_norm_type)
                for _ in range(num_blocks[1])
            ]
        )
        self.up2_1 = RestormerUpsample2D(dim * 2)
        self.decoder_level1 = nn.Sequential(
            *[
                RestormerBlock2D(dim * 2, heads[0], ffn_expansion_factor, bias, layer_norm_type)
                for _ in range(num_blocks[0])
            ]
        )
        self.refinement = nn.Sequential(
            *[
                RestormerBlock2D(dim * 2, heads[0], ffn_expansion_factor, bias, layer_norm_type)
                for _ in range(int(num_refinement_blocks))
            ]
        )
        self.output = nn.Conv2d(dim * 2, out_channels, kernel_size=3, padding=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        prompt = self.dict_generator(x)
        enc1_in = self.patch_embed(x)
        enc1_in, loss_tmp = self.spatial_routing_encoder_level1(enc1_in, prompt)
        loss_importance = loss_tmp
        enc1_out = self.encoder_level1(enc1_in)
        enc2_in = self.down1_2(enc1_out)
        enc2_in, loss_tmp = self.spatial_routing_encoder_level2(enc2_in, prompt)
        loss_importance = loss_importance + loss_tmp
        enc2_out = self.encoder_level2(enc2_in)
        enc3_in = self.down2_3(enc2_out)
        enc3_in, loss_tmp = self.spatial_routing_encoder_level3(enc3_in, prompt)
        loss_importance = loss_importance + loss_tmp
        enc3_out = self.encoder_level3(enc3_in)
        enc4_in = self.down3_4(enc3_out)
        enc4_in = self.channel_routing_latent(enc4_in, prompt)
        latent = self.latent(enc4_in)

        dec3_in = self.up4_3(latent)
        dec3_in = torch.cat([dec3_in, enc3_out], dim=1)
        dec3_in = self.reduce_chan_level3(dec3_in)
        dec3_in = self.channel_routing_decoder_level3(dec3_in, prompt)
        dec3_out = self.decoder_level3(dec3_in)
        dec2_in = self.up3_2(dec3_out)
        dec2_in = torch.cat([dec2_in, enc2_out], dim=1)
        dec2_in = self.reduce_chan_level2(dec2_in)
        dec2_in = self.channel_routing_decoder_level2(dec2_in, prompt)
        dec2_out = self.decoder_level2(dec2_in)
        dec1_in = self.up2_1(dec2_out)
        dec1_in = torch.cat([dec1_in, enc1_out], dim=1)
        dec1_in = self.channel_routing_decoder_level1(dec1_in, prompt)
        dec1_out = self.decoder_level1(dec1_in)
        dec1_out = self.refinement(dec1_out)
        restored = self.output(dec1_out) + x
        if self.training:
            return restored, loss_importance
        return restored


class AMIR3D(DirectDenoiserMixin, nn.Module):
    """Official 2D AMIR applied slice-wise to 3D LDCT volumes."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        dim: int = 42,
        num_blocks: Sequence[int] | int = (5, 7, 7, 9),
        num_refinement_blocks: int = 4,
        heads: Sequence[int] | int = (1, 2, 4, 8),
        ffn_expansion_factor: float = 2.66,
        bias: bool = False,
        layer_norm_type: str = "WithBias",
        dual_pixel_task: bool = False,
        pad_to_multiple: int = 8,
        slice_batch_size: int = 0,
        # Backward-compatible aliases from the previous compact 3D approximation.
        inp_channels: int | None = None,
        base_channels: int | None = None,
        expansion: float | None = None,
        LayerNorm_type: str | None = None,
        **_: object,
    ) -> None:
        super().__init__()
        if inp_channels is not None:
            in_channels = int(inp_channels)
        if base_channels is not None:
            dim = int(base_channels)
        if expansion is not None:
            ffn_expansion_factor = float(expansion)
        if LayerNorm_type is not None:
            layer_norm_type = str(LayerNorm_type)
        self.pad_to_multiple = int(pad_to_multiple)
        if self.pad_to_multiple <= 0:
            raise ValueError("pad_to_multiple must be positive.")
        self.slice_batch_size = int(slice_batch_size)
        if self.slice_batch_size < 0:
            raise ValueError("slice_batch_size must be non-negative.")
        self.last_aux_loss: torch.Tensor | None = None
        self.net2d = AMIR2D(
            in_channels=in_channels,
            out_channels=out_channels,
            dim=dim,
            num_blocks=num_blocks,
            num_refinement_blocks=num_refinement_blocks,
            heads=heads,
            ffn_expansion_factor=ffn_expansion_factor,
            bias=bias,
            layer_norm_type=layer_norm_type,
            dual_pixel_task=dual_pixel_task,
        )

    def _pad_2d(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        h, w = x.shape[-2:]
        pad_h = (self.pad_to_multiple - h % self.pad_to_multiple) % self.pad_to_multiple
        pad_w = (self.pad_to_multiple - w % self.pad_to_multiple) % self.pad_to_multiple
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        return x, pad_h, pad_w

    @staticmethod
    def _crop_2d(x: torch.Tensor, pad_h: int, pad_w: int) -> torch.Tensor:
        if pad_h:
            x = x[..., :-pad_h, :]
        if pad_w:
            x = x[..., :-pad_w]
        return x

    def _forward_2d(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        result = self.net2d(x)
        if isinstance(result, tuple):
            return result[0], result[1]
        return result, None

    def denoise(self, x: torch.Tensor, s: torch.Tensor, region_id: torch.Tensor) -> torch.Tensor:
        del s, region_id
        b, c, d, h, w = x.shape
        slices = x.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)
        slices, pad_h, pad_w = self._pad_2d(slices)
        aux_losses: list[torch.Tensor] = []
        if self.slice_batch_size > 0 and slices.shape[0] > self.slice_batch_size:
            outputs = []
            for chunk in slices.split(self.slice_batch_size, dim=0):
                out_chunk, aux_loss = self._forward_2d(chunk)
                outputs.append(out_chunk)
                if aux_loss is not None:
                    aux_losses.append(aux_loss.reshape(()))
            out = torch.cat(outputs, dim=0)
        else:
            out, aux_loss = self._forward_2d(slices)
            if aux_loss is not None:
                aux_losses.append(aux_loss.reshape(()))
        self.last_aux_loss = torch.stack(aux_losses).mean() if aux_losses else None
        out = self._crop_2d(out, pad_h, pad_w)
        out_channels = out.shape[1]
        return out.reshape(b, d, out_channels, h, w).permute(0, 2, 1, 3, 4).contiguous()


def _rddm_extract(values: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
    gathered = values.gather(0, t)
    return gathered.reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))


def _rddm_beta_schedule(timesteps: int, beta_start: float, beta_end: float) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)


def _rddm_gen_coefficients(timesteps: int, schedule: str, sum_scale: float = 1.0) -> torch.Tensor:
    x = torch.linspace(1, timesteps, timesteps, dtype=torch.float32)
    if schedule == "decreased":
        x = torch.flip(x, dims=[0])
    elif schedule != "increased":
        x = torch.ones(timesteps, dtype=torch.float32)
    coeffs = x / x.sum()
    return coeffs * float(sum_scale)


class RDDMUNet3DPredictor(nn.Module):
    """3D UNet predictor used inside the RDDM residual/noise diffusion process."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        channel_mults: Sequence[int] = (1, 2, 4, 8),
        time_embed_dim: int = 32,
        cond_dim: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        channels = [base_channels * int(mult) for mult in channel_mults]
        if not channels:
            raise ValueError("channel_mults must contain at least one value.")
        self.time = nn.Sequential(
            SinusoidalEmbedding(time_embed_dim),
            nn.Linear(time_embed_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.in_conv = nn.Conv3d(in_channels, channels[0], kernel_size=3, padding=1)
        self.enc_blocks = nn.ModuleList([FiLMResBlock3D(ch, ch, cond_dim, dropout) for ch in channels])
        self.downs = nn.ModuleList(
            [
                nn.Conv3d(channels[idx], channels[idx + 1], kernel_size=3, stride=2, padding=1)
                for idx in range(len(channels) - 1)
            ]
        )
        self.bottleneck = FiLMResBlock3D(channels[-1], channels[-1], cond_dim, dropout)
        self.up_blocks = nn.ModuleList(
            [
                FiLMResBlock3D(channels[idx + 1] + channels[idx], channels[idx], cond_dim, dropout)
                for idx in reversed(range(len(channels) - 1))
            ]
        )
        self.out_norm = nn.GroupNorm(_groups(channels[0]), channels[0])
        self.out_conv = nn.Conv3d(channels[0], out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, s: torch.Tensor, region_id: torch.Tensor) -> torch.Tensor:
        del region_id
        cond = self.time(s)
        h = self.in_conv(x)
        skips: List[torch.Tensor] = []
        for idx, block in enumerate(self.enc_blocks):
            h = block(h, cond)
            skips.append(h)
            if idx < len(self.downs):
                h = self.downs[idx](h)
        h = self.bottleneck(h, cond)
        if skips:
            skips.pop()
        for block in self.up_blocks:
            skip = skips.pop()
            h = F.interpolate(h, size=skip.shape[-3:], mode="trilinear", align_corners=False)
            h = torch.cat([h, skip], dim=1)
            h = block(h, cond)
        return self.out_conv(F.silu(self.out_norm(h)))


class ResidualDiffusionUNet3D(DirectDenoiserMixin, nn.Module):
    """RDDM residual/noise diffusion wrapper with a 3D UNet predictor."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        channel_mults: Sequence[int] = (1, 2, 4, 8),
        time_embed_dim: int = 32,
        cond_dim: int = 64,
        dropout: float = 0.0,
        timesteps: int = 1000,
        sampling_timesteps: int = 10,
        objective: str = "pred_res",
        loss_type: str = "l2",
        schedule: str = "official",
        condition: bool = True,
        sum_scale: float = 1.0,
        ddim_sampling_eta: float = 0.0,
        clip_denoised: bool = False,
        **_: object,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        if self.in_channels != self.out_channels:
            raise ValueError("ResidualDiffusionUNet3D requires in_channels == out_channels.")
        self.condition = bool(condition)
        if not self.condition:
            raise ValueError("This in-framework RDDM baseline currently supports conditional restoration only.")
        self.objective = str(objective)
        if self.objective not in {"pred_res", "pred_noise", "pred_res_noise"}:
            raise ValueError("objective must be 'pred_res', 'pred_noise', or 'pred_res_noise'.")
        self.loss_type = str(loss_type).lower()
        if self.loss_type not in {"l1", "l2", "mse"}:
            raise ValueError("loss_type must be 'l1' or 'l2'.")
        self.schedule = str(schedule).lower()
        if self.schedule not in {"official", "rddm", "founddiff_ddim", "linear_beta", "ddim"}:
            raise ValueError("schedule must be 'official' or 'founddiff_ddim'.")
        self.num_timesteps = int(timesteps)
        if self.num_timesteps <= 0:
            raise ValueError("timesteps must be positive.")
        self.sampling_timesteps = int(sampling_timesteps)
        if self.sampling_timesteps <= 0 or self.sampling_timesteps > self.num_timesteps:
            raise ValueError("sampling_timesteps must be in [1, timesteps].")
        self.sum_scale = float(sum_scale) if float(sum_scale) != 0.0 else 0.01
        self.ddim_sampling_eta = 0.0 if self.condition else float(ddim_sampling_eta)
        self.clip_denoised = bool(clip_denoised)

        predictor_in_channels = self.in_channels * 2
        self.res_predictor = RDDMUNet3DPredictor(
            in_channels=predictor_in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            channel_mults=channel_mults,
            time_embed_dim=time_embed_dim,
            cond_dim=cond_dim,
            dropout=dropout,
        )
        self.noise_predictor = None
        if self.objective in {"pred_noise", "pred_res_noise"}:
            self.noise_predictor = RDDMUNet3DPredictor(
                in_channels=predictor_in_channels,
                out_channels=out_channels,
                base_channels=base_channels,
                channel_mults=channel_mults,
                time_embed_dim=time_embed_dim,
                cond_dim=cond_dim,
                dropout=dropout,
            )

        if self.schedule in {"official", "rddm"}:
            alphas = _rddm_gen_coefficients(self.num_timesteps, "decreased")
            betas2 = _rddm_gen_coefficients(self.num_timesteps, "increased", sum_scale=self.sum_scale)
            alphas_cumsum = alphas.cumsum(dim=0).clip(0.0, 1.0)
            betas2_cumsum = betas2.cumsum(dim=0).clip(0.0, 1.0)
            alphas_cumsum_prev = F.pad(alphas_cumsum[:-1], (1, 0), value=1.0)
            betas2_cumsum_prev = F.pad(betas2_cumsum[:-1], (1, 0), value=1.0)
        else:
            betas = _rddm_beta_schedule(self.num_timesteps, beta_start=0.0001, beta_end=0.02)
            alphas_base = 1.0 - betas
            alphas_cumprod = torch.cumprod(alphas_base, dim=0)
            alphas_cumsum = 1.0 - alphas_cumprod.sqrt()
            betas2_cumsum = 1.0 - alphas_cumprod
            alphas_cumsum_prev = F.pad(alphas_cumsum[:-1], (1, 0), value=1.0)
            betas2_cumsum_prev = F.pad(betas2_cumsum[:-1], (1, 0), value=1.0)
            alphas = alphas_cumsum - alphas_cumsum_prev
            alphas[0] = 0.0
            betas2 = betas2_cumsum - betas2_cumsum_prev
            betas2[0] = 0.0
        betas_cumsum = betas2_cumsum.sqrt()
        posterior_variance = betas2 * betas2_cumsum_prev / betas2_cumsum
        posterior_variance[0] = 0.0

        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumsum", alphas_cumsum)
        self.register_buffer("one_minus_alphas_cumsum", 1.0 - alphas_cumsum)
        self.register_buffer("betas2", betas2)
        self.register_buffer("betas", betas2.sqrt())
        self.register_buffer("betas2_cumsum", betas2_cumsum)
        self.register_buffer("betas_cumsum", betas_cumsum)
        self.register_buffer("posterior_mean_coef1", betas2_cumsum_prev / betas2_cumsum)
        self.register_buffer(
            "posterior_mean_coef2",
            (betas2 * alphas_cumsum_prev - betas2_cumsum_prev * alphas) / betas2_cumsum,
        )
        self.register_buffer("posterior_mean_coef3", betas2 / betas2_cumsum)
        self.register_buffer("posterior_variance", posterior_variance)
        self.register_buffer("posterior_log_variance_clipped", torch.log(posterior_variance.clamp(min=1.0e-20)))
        self.posterior_mean_coef1[0] = 0.0
        self.posterior_mean_coef2[0] = 0.0
        self.posterior_mean_coef3[0] = 1.0
        self.one_minus_alphas_cumsum[-1] = 1.0e-6

    def _maybe_clip(self, x: torch.Tensor) -> torch.Tensor:
        return x.clamp(-1.0, 1.0) if self.clip_denoised else x

    def _loss_fn(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "l1":
            return F.l1_loss(pred, target)
        return F.mse_loss(pred, target)

    def q_sample(self, x_start: torch.Tensor, x_res: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return (
            x_start
            + _rddm_extract(self.alphas_cumsum, t, x_start.shape) * x_res
            + _rddm_extract(self.betas_cumsum, t, x_start.shape) * noise
        )

    def predict_noise_from_res(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        x_input: torch.Tensor,
        pred_res: torch.Tensor,
    ) -> torch.Tensor:
        return (
            x_t
            - x_input
            - (_rddm_extract(self.alphas_cumsum, t, x_t.shape) - 1.0) * pred_res
        ) / _rddm_extract(self.betas_cumsum, t, x_t.shape)

    def predict_start_from_xinput_noise(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        x_input: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        return (
            x_t
            - _rddm_extract(self.alphas_cumsum, t, x_t.shape) * x_input
            - _rddm_extract(self.betas_cumsum, t, x_t.shape) * noise
        ) / _rddm_extract(self.one_minus_alphas_cumsum, t, x_t.shape)

    def predict_start_from_res_noise(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        x_res: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        return (
            x_t
            - _rddm_extract(self.alphas_cumsum, t, x_t.shape) * x_res
            - _rddm_extract(self.betas_cumsum, t, x_t.shape) * noise
        )

    def _model_input(self, x_t: torch.Tensor, x_input: torch.Tensor) -> torch.Tensor:
        return torch.cat((x_t, x_input), dim=1)

    def _prediction_times(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.schedule in {"official", "rddm"}:
            time = t.to(dtype=self.alphas_cumsum.dtype)
            return time, time
        return self.alphas_cumsum[t] * self.num_timesteps, self.betas_cumsum[t] * self.num_timesteps

    def _predict_res_noise(
        self,
        x_input: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_in = self._model_input(x_t, x_input)
        res_time, noise_time = self._prediction_times(t)
        if self.objective == "pred_res":
            pred_res = self._maybe_clip(self.res_predictor(x_in, res_time, torch.zeros_like(t)))
            pred_noise = self.predict_noise_from_res(x_t, t, x_input, pred_res)
            x_start = self._maybe_clip(x_input - pred_res)
        elif self.objective == "pred_noise":
            if self.noise_predictor is None:
                raise RuntimeError("noise_predictor is required for objective='pred_noise'.")
            pred_noise = self.noise_predictor(x_in, noise_time, torch.zeros_like(t))
            x_start = self._maybe_clip(self.predict_start_from_xinput_noise(x_t, t, x_input, pred_noise))
            pred_res = self._maybe_clip(x_input - x_start)
        else:
            if self.noise_predictor is None:
                raise RuntimeError("noise_predictor is required for objective='pred_res_noise'.")
            pred_res = self._maybe_clip(self.res_predictor(x_in, res_time, torch.zeros_like(t)))
            pred_noise = self.noise_predictor(x_in, noise_time, torch.zeros_like(t))
            x_start = self._maybe_clip(self.predict_start_from_res_noise(x_t, t, pred_res, pred_noise))
        return pred_res, pred_noise, x_start

    def rddm_loss(self, x_input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        t = torch.randint(0, self.num_timesteps, (target.shape[0],), device=target.device).long()
        noise = torch.randn_like(target)
        x_res = x_input - target
        x_t = self.q_sample(target, x_res, t, noise)
        x_in = self._model_input(x_t, x_input)
        res_time, noise_time = self._prediction_times(t)
        losses: list[torch.Tensor] = []
        if self.objective in {"pred_res", "pred_res_noise"}:
            pred_res = self.res_predictor(x_in, res_time, torch.zeros_like(t))
            losses.append(self._loss_fn(pred_res, x_res))
        if self.objective in {"pred_noise", "pred_res_noise"}:
            if self.noise_predictor is None:
                raise RuntimeError("noise_predictor is required for noise prediction objectives.")
            pred_noise = self.noise_predictor(x_in, noise_time, torch.zeros_like(t))
            losses.append(self._loss_fn(pred_noise, noise))
        return torch.stack(losses).sum()

    @torch.no_grad()
    def _ddim_sample(self, x_input: torch.Tensor) -> torch.Tensor:
        batch = x_input.shape[0]
        img = x_input + math.sqrt(self.sum_scale) * torch.randn_like(x_input)
        times = torch.linspace(-1, self.num_timesteps - 1, steps=self.sampling_timesteps + 1, device=x_input.device)
        time_pairs = list(zip(reversed(times.int().tolist()[1:]), reversed(times.int().tolist()[:-1])))
        for time, time_next in time_pairs:
            t = torch.full((batch,), time, device=x_input.device, dtype=torch.long)
            pred_res, pred_noise, x_start = self._predict_res_noise(x_input, img, t)
            if time_next < 0:
                img = x_start
                continue
            alpha_cumsum = self.alphas_cumsum[time]
            alpha_cumsum_next = self.alphas_cumsum[time_next]
            alpha = alpha_cumsum - alpha_cumsum_next
            betas2_cumsum = self.betas2_cumsum[time]
            betas2_cumsum_next = self.betas2_cumsum[time_next]
            betas2 = betas2_cumsum - betas2_cumsum_next
            sigma2 = self.ddim_sampling_eta * (betas2 * betas2_cumsum_next / betas2_cumsum)
            if self.ddim_sampling_eta == 0:
                noise = 0
            else:
                noise = torch.randn_like(img)
            img = (
                img
                - alpha * pred_res
                - (self.betas_cumsum[time] - (betas2_cumsum_next - sigma2).sqrt()) * pred_noise
                + sigma2.sqrt() * noise
            )
        return self._maybe_clip(img)

    def denoise(self, x: torch.Tensor, s: torch.Tensor, region_id: torch.Tensor) -> torch.Tensor:
        del s, region_id
        return self._ddim_sample(x)


def _corediff_linear_alpha_schedule(timesteps: int) -> torch.Tensor:
    alphas = 1.0 - torch.linspace(0, timesteps, timesteps) / float(timesteps)
    return torch.clip(alphas, 0.0, 0.999)


def _extract_schedule(values: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
    gathered = values.gather(0, t)
    return gathered.reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))


class CoreDiffSinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        if half_dim < 2:
            raise ValueError("CoreDiff time_dim must be at least 4.")
        emb = math.log(10000.0) / float(half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=x.device, dtype=x.dtype) * -emb)
        emb = x[:, None].float() * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class CoreDiffSingleConv2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class CoreDiffUp2D(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, (diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2))
        return x2 + x1


class CoreDiffOutConv2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class CoreDiffAdjustNet2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 64, middle_channels: int = 32) -> None:
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, middle_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
            nn.Conv2d(middle_channels, middle_channels * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
            nn.Conv2d(middle_channels * 2, middle_channels * 4, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
            nn.Conv2d(middle_channels * 4, out_channels * 2, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = F.adaptive_avg_pool2d(self.model(x), (1, 1))
        return out[:, : out.shape[1] // 2], out[:, out.shape[1] // 2 :]


class CoreDiffUNet2D(nn.Module):
    """CLEAR-Net restoration network from qgao21/CoreDiff."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_channels: int = 64,
        time_dim: int = 32,
        adjust_in_channels: int = 2,
    ) -> None:
        super().__init__()
        c1 = int(base_channels)
        c2 = c1 * 2
        c3 = c1 * 4
        adjust_mid = max(1, c1 // 2)
        self.time_mlp = nn.Sequential(
            CoreDiffSinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim * 4),
            nn.GELU(),
            nn.Linear(time_dim * 4, time_dim),
        )
        self.inc = nn.Sequential(CoreDiffSingleConv2D(in_channels, c1), CoreDiffSingleConv2D(c1, c1))
        self.down1 = nn.AvgPool2d(2)
        self.mlp1 = nn.Sequential(nn.GELU(), nn.Linear(time_dim, c1))
        self.adjust1 = CoreDiffAdjustNet2D(adjust_in_channels, c1, adjust_mid)
        self.conv1 = nn.Sequential(
            CoreDiffSingleConv2D(c1, c2),
            CoreDiffSingleConv2D(c2, c2),
            CoreDiffSingleConv2D(c2, c2),
        )
        self.down2 = nn.AvgPool2d(2)
        self.mlp2 = nn.Sequential(nn.GELU(), nn.Linear(time_dim, c2))
        self.adjust2 = CoreDiffAdjustNet2D(adjust_in_channels, c2, adjust_mid)
        self.conv2 = nn.Sequential(
            CoreDiffSingleConv2D(c2, c3),
            CoreDiffSingleConv2D(c3, c3),
            CoreDiffSingleConv2D(c3, c3),
            CoreDiffSingleConv2D(c3, c3),
            CoreDiffSingleConv2D(c3, c3),
            CoreDiffSingleConv2D(c3, c3),
        )
        self.up1 = CoreDiffUp2D(c3)
        self.mlp3 = nn.Sequential(nn.GELU(), nn.Linear(time_dim, c2))
        self.adjust3 = CoreDiffAdjustNet2D(adjust_in_channels, c2, adjust_mid)
        self.conv3 = nn.Sequential(
            CoreDiffSingleConv2D(c2, c2),
            CoreDiffSingleConv2D(c2, c2),
            CoreDiffSingleConv2D(c2, c2),
        )
        self.up2 = CoreDiffUp2D(c2)
        self.mlp4 = nn.Sequential(nn.GELU(), nn.Linear(time_dim, c1))
        self.adjust4 = CoreDiffAdjustNet2D(adjust_in_channels, c1, adjust_mid)
        self.conv4 = nn.Sequential(CoreDiffSingleConv2D(c1, c1), CoreDiffSingleConv2D(c1, c1))
        self.outc = CoreDiffOutConv2D(c1, out_channels)

    @staticmethod
    def _condition(condition: torch.Tensor) -> torch.Tensor:
        return condition.reshape(condition.shape[0], condition.shape[1], 1, 1)

    def _apply_time_or_adjust(
        self,
        x: torch.Tensor,
        condition: torch.Tensor,
        adjust_net: CoreDiffAdjustNet2D,
        x_adjust: torch.Tensor,
        adjust: bool,
    ) -> torch.Tensor:
        condition = self._condition(condition)
        if adjust:
            gamma, beta = adjust_net(x_adjust)
            return x + gamma * condition + beta
        return x + condition

    def forward(self, x: torch.Tensor, t: torch.Tensor, x_adjust: torch.Tensor, adjust: bool) -> torch.Tensor:
        inx = self.inc(x)
        time_emb = self.time_mlp(t)
        down1 = self._apply_time_or_adjust(self.down1(inx), self.mlp1(time_emb), self.adjust1, x_adjust, adjust)
        conv1 = self.conv1(down1)
        down2 = self._apply_time_or_adjust(self.down2(conv1), self.mlp2(time_emb), self.adjust2, x_adjust, adjust)
        conv2 = self.conv2(down2)
        up1 = self._apply_time_or_adjust(self.up1(conv2, conv1), self.mlp3(time_emb), self.adjust3, x_adjust, adjust)
        conv3 = self.conv3(up1)
        up2 = self._apply_time_or_adjust(self.up2(conv3, inx), self.mlp4(time_emb), self.adjust4, x_adjust, adjust)
        return self.outc(self.conv4(up2))


class CoreDiffNetwork2D(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_channels: int = 64,
        time_dim: int = 32,
        context: bool = True,
    ) -> None:
        super().__init__()
        self.context = bool(context)
        self.out_channels = int(out_channels)
        self.unet = CoreDiffUNet2D(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            time_dim=time_dim,
            adjust_in_channels=out_channels * 2,
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        x_end: torch.Tensor,
        adjust: bool = True,
    ) -> torch.Tensor:
        x_middle = x[:, self.out_channels : self.out_channels * 2] if self.context else x
        x_adjust = torch.cat((y, x_end), dim=1)
        return self.unet(x, t, x_adjust, adjust=adjust) + x_middle


class CoreDiffUNet3D(DirectDenoiserMixin, nn.Module):
    """Official CoreDiff CLEAR-Net and cold-diffusion sampling, applied slice-wise."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 64,
        time_dim: int = 32,
        timesteps: int = 10,
        context: bool = True,
        sampling_routine: str = "ddim",
        only_adjust_two_step: bool = True,
        start_adjust_iter: int = 1,
        inference_n_iter: int = 150000,
        clamp_output: bool = False,
        slice_batch_size: int = 0,
        # Backward-compatible aliases from the previous compact 3D approximation.
        channel_mults: Sequence[int] | None = None,
        time_embed_dim: int | None = None,
        cond_dim: int | None = None,
        dropout: float | None = None,
        **_: object,
    ) -> None:
        del channel_mults, cond_dim, dropout
        super().__init__()
        if time_embed_dim is not None:
            time_dim = int(time_embed_dim)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        if self.in_channels != self.out_channels:
            raise ValueError("CoreDiffUNet3D requires in_channels == out_channels for residual restoration.")
        self.context = bool(context)
        self.timesteps = int(timesteps)
        if self.timesteps <= 0:
            raise ValueError("timesteps must be positive.")
        self.sampling_routine = str(sampling_routine)
        if self.sampling_routine not in {"ddim", "x0_step_down"}:
            raise ValueError("sampling_routine must be 'ddim' or 'x0_step_down'.")
        self.only_adjust_two_step = bool(only_adjust_two_step)
        self.start_adjust_iter = int(start_adjust_iter)
        self.inference_n_iter = int(inference_n_iter)
        self.clamp_output = bool(clamp_output)
        self.slice_batch_size = int(slice_batch_size)
        if self.slice_batch_size < 0:
            raise ValueError("slice_batch_size must be non-negative.")
        net_in_channels = self.in_channels * 3 if self.context else self.in_channels
        self.net2d = CoreDiffNetwork2D(
            in_channels=net_in_channels,
            out_channels=self.out_channels,
            base_channels=base_channels,
            time_dim=time_dim,
            context=self.context,
        )
        alphas = _corediff_linear_alpha_schedule(self.timesteps)
        self.register_buffer("alphas_cumprod", alphas)
        self.register_buffer("one_minus_alphas_cumprod", 1.0 - alphas)

    def q_sample(self, x_start: torch.Tensor, x_end: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return _extract_schedule(self.alphas_cumprod, t, x_start.shape) * x_start + _extract_schedule(
            self.one_minus_alphas_cumprod,
            t,
            x_start.shape,
        ) * x_end

    def get_x2_bar_from_xt(self, x1_bar: torch.Tensor, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return (xt - _extract_schedule(self.alphas_cumprod, t, x1_bar.shape) * x1_bar) / _extract_schedule(
            self.one_minus_alphas_cumprod,
            t,
            x1_bar.shape,
        )

    def _volume_to_slices(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int, int, int, int]:
        b, c, d, h, w = x.shape
        return x.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w), b, c, d, h, w

    def _context_from_volume(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int, int, int, int]:
        b, c, d, h, w = x.shape
        if not self.context:
            return self._volume_to_slices(x)
        padded = F.pad(x, (0, 0, 0, 0, 1, 1), mode="replicate")
        context = torch.cat([padded[:, :, idx : idx + d] for idx in range(3)], dim=1)
        return context.permute(0, 2, 1, 3, 4).reshape(b * d, c * 3, h, w), b, c, d, h, w

    def _middle(self, context: torch.Tensor) -> torch.Tensor:
        if not self.context:
            return context
        return context[:, self.in_channels : self.in_channels * 2]

    def _with_middle(self, context: torch.Tensor, middle: torch.Tensor) -> torch.Tensor:
        if not self.context:
            return middle
        return torch.cat([context[:, : self.in_channels], middle, context[:, self.in_channels * 2 :]], dim=1)

    def _to_volume(self, slices: torch.Tensor, b: int, d: int, h: int, w: int) -> torch.Tensor:
        out_channels = slices.shape[1]
        return slices.reshape(b, d, out_channels, h, w).permute(0, 2, 1, 3, 4).contiguous()

    def _run_net2d(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        x_end: torch.Tensor,
        adjust: bool,
    ) -> torch.Tensor:
        if self.slice_batch_size > 0 and x.shape[0] > self.slice_batch_size:
            outputs = []
            for x_chunk, t_chunk, y_chunk, end_chunk in zip(
                x.split(self.slice_batch_size, dim=0),
                t.split(self.slice_batch_size, dim=0),
                y.split(self.slice_batch_size, dim=0),
                x_end.split(self.slice_batch_size, dim=0),
            ):
                outputs.append(self.net2d(x_chunk, t_chunk, y_chunk, end_chunk, adjust=adjust))
            return torch.cat(outputs, dim=0)
        return self.net2d(x, t, y, x_end, adjust=adjust)

    def corediff_loss(self, x: torch.Tensor, target: torch.Tensor, n_iter: int = 1) -> torch.Tensor:
        context, _, _, _, _, _ = self._context_from_volume(x)
        target_slices, _, _, _, _, _ = self._volume_to_slices(target)
        x_end = self._middle(context)
        t_single = torch.randint(0, self.timesteps, (1,), device=x.device).long()
        t = t_single.repeat(context.shape[0])
        x_mix_middle = self.q_sample(x_start=target_slices, x_end=x_end, t=t)
        x_mix = self._with_middle(context, x_mix_middle)

        if self.only_adjust_two_step or n_iter < self.start_adjust_iter:
            adjust = False
        else:
            adjust = t_single.item() != self.timesteps - 1
        x_recon = self._run_net2d(x_mix, t, target_slices, x_end, adjust=adjust)

        if n_iter >= self.start_adjust_iter and t_single.item() >= 1:
            t_sub1 = (t - 1).clamp(min=0)
            x_mix_sub1_middle = self.q_sample(x_start=x_recon, x_end=x_end, t=t_sub1)
            x_mix_sub1 = self._with_middle(context, x_mix_sub1_middle)
            x_recon_sub1 = self._run_net2d(x_mix_sub1, t_sub1, x_recon, x_end, adjust=True)
        else:
            x_recon_sub1 = x_recon
        return 0.5 * F.mse_loss(x_recon, target_slices) + 0.5 * F.mse_loss(x_recon_sub1, target_slices)

    def _sample_slices(self, context: torch.Tensor, t: int | None = None, n_iter: int | None = None) -> torch.Tensor:
        t_current = int(self.timesteps if t is None else t)
        n_iter = self.inference_n_iter if n_iter is None else int(n_iter)
        img = self._middle(context)
        noise = img
        x1_bar = img
        while t_current:
            step = torch.full((context.shape[0],), t_current - 1, dtype=torch.long, device=context.device)
            full_img = self._with_middle(context, img)
            if self.sampling_routine == "x0_step_down":
                adjust = t_current != self.timesteps
            else:
                adjust = not (t_current == self.timesteps or n_iter < self.start_adjust_iter)
            x1_bar = self._run_net2d(full_img, step, x1_bar, noise, adjust=adjust)
            x2_bar = noise if self.sampling_routine == "x0_step_down" else self.get_x2_bar_from_xt(x1_bar, img, step)

            xt_bar = self.q_sample(x_start=x1_bar, x_end=x2_bar, t=step)
            xt_sub1_bar = x1_bar
            if t_current - 1 != 0:
                step2 = torch.full((context.shape[0],), t_current - 2, dtype=torch.long, device=context.device)
                xt_sub1_bar = self.q_sample(x_start=x1_bar, x_end=x2_bar, t=step2)
            img = img - xt_bar + xt_sub1_bar
            t_current -= 1
        return img.clamp(0.0, 1.0) if self.clamp_output else img

    def denoise(self, x: torch.Tensor, s: torch.Tensor, region_id: torch.Tensor) -> torch.Tensor:
        del s, region_id
        context, b, _, d, h, w = self._context_from_volume(x)
        out = self._sample_slices(context)
        return self._to_volume(out, b, d, h, w)
