"""Whole-volume scoring used for the dose benchmarks."""

import torch

from cdfm_ldct.metrics.image_metrics import mae, psnr, rescale_range, rmse, ssim2d_slices


def score_volume(pred, target, only_psnr=False):
    if pred.shape != target.shape:
        raise ValueError("Prediction and reference shapes differ.")
    if not bool(torch.isfinite(pred).all() and torch.isfinite(target).all()):
        raise ValueError("Prediction and reference must be finite.")
    # Evaluate with data range 1 without clipping predictions.
    pred, target = (rescale_range(v, (-1, 1)) for v in (pred, target))
    result = {"psnr": psnr(pred, target, 1.0).item()}
    if not only_psnr:
        result["mae_hu"] = 3000.0 * mae(pred, target).item()
        result["rmse_hu"] = 3000.0 * rmse(pred, target).item()
        # Axial slices are equally weighted. Chunking avoids whole-volume SSIM maps.
        slices = pred.shape[-3]
        total = 0.0
        for start in range(0, slices, 16):
            a = pred[..., start:start + 16, :, :]
            b = target[..., start:start + 16, :, :]
            total += a.shape[-3] * ssim2d_slices(a, b, 1.0, 11, 1.5).item()
        result["ssim"] = total / slices
    return result
