from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(pred - target))


def rmse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(F.mse_loss(pred, target))


def psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 2.0) -> torch.Tensor:
    mse = F.mse_loss(pred, target).clamp_min(1e-12)
    return 20.0 * torch.log10(torch.tensor(float(data_range), device=pred.device)) - 10.0 * torch.log10(mse)


def _as_2d_slice_batch(volume: torch.Tensor) -> torch.Tensor:
    """Convert a 3D medical volume to a 2D slice batch `(N, C, H, W)`."""

    if volume.ndim == 2:
        return volume.unsqueeze(0).unsqueeze(0)
    if volume.ndim == 3:
        return volume.unsqueeze(1)
    if volume.ndim == 4:
        return volume.permute(1, 0, 2, 3).contiguous()
    if volume.ndim == 5:
        b, c, d, h, w = volume.shape
        return volume.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w).contiguous()
    raise ValueError(f"Expected 2D, 3D, 4D, or 5D tensor, got shape {tuple(volume.shape)}")


def _gaussian_kernel_2d(
    window_size: int,
    sigma: float,
    channels: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2.0
    kernel_1d = torch.exp(-(coords**2) / (2.0 * float(sigma) ** 2))
    kernel_1d = kernel_1d / kernel_1d.sum().clamp_min(1e-12)
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    kernel_2d = kernel_2d / kernel_2d.sum().clamp_min(1e-12)
    return kernel_2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


def _filter2d_reflect_same(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    pad_h = kernel.shape[-2] // 2
    pad_w = kernel.shape[-1] // 2
    x = F.pad(x, (pad_w, pad_w, pad_h, pad_h), mode="reflect")
    return F.conv2d(x, kernel, groups=x.shape[1])


def ssim2d_slices(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    """FoundDiff-style SSIM: 2D Gaussian-window SSIM averaged over CT slices."""

    pred_2d = _as_2d_slice_batch(pred).float()
    target_2d = _as_2d_slice_batch(target).float()
    if pred_2d.shape != target_2d.shape:
        raise ValueError(f"Expected equal shapes, got {tuple(pred_2d.shape)} and {tuple(target_2d.shape)}")
    if pred_2d.shape[-1] <= window_size or pred_2d.shape[-2] <= window_size:
        raise ValueError(f"SSIM window_size={window_size} is too large for shape {tuple(pred_2d.shape)}")

    channels = pred_2d.shape[1]
    kernel = _gaussian_kernel_2d(
        window_size,
        sigma,
        channels,
        device=pred_2d.device,
        dtype=pred_2d.dtype,
    )
    c1 = (0.01 * float(data_range)) ** 2
    c2 = (0.03 * float(data_range)) ** 2

    mu_x = _filter2d_reflect_same(pred_2d, kernel)
    mu_y = _filter2d_reflect_same(target_2d, kernel)
    mu_x_sq = mu_x.pow(2)
    mu_y_sq = mu_y.pow(2)
    mu_xy = mu_x * mu_y
    sigma_x_sq = _filter2d_reflect_same(pred_2d * pred_2d, kernel) - mu_x_sq
    sigma_y_sq = _filter2d_reflect_same(target_2d * target_2d, kernel) - mu_y_sq
    sigma_xy = _filter2d_reflect_same(pred_2d * target_2d, kernel) - mu_xy

    ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)) / (
        (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    )
    return torch.clamp(ssim_map, min=0.0, max=1.0).mean()


def rescale_range(
    tensor: torch.Tensor,
    input_range: Optional[Tuple[float, float]] = None,
    output_range: Tuple[float, float] = (0.0, 1.0),
) -> torch.Tensor:
    if input_range is None:
        return tensor.float()
    in_min, in_max = float(input_range[0]), float(input_range[1])
    out_min, out_max = float(output_range[0]), float(output_range[1])
    denom = max(in_max - in_min, 1e-12)
    tensor = (tensor.float() - in_min) / denom
    return tensor * (out_max - out_min) + out_min
