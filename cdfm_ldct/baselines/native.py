"""Model presets, objectives, and volume inference for the local comparisons."""

from itertools import islice, product

import torch
import torch.nn.functional as F

from cdfm_ldct.baselines.native_models import (
    AMIR3D,
    CoreDiffUNet3D,
    PDFREDCNN3D,
    REDCNN3D,
    ResidualDiffusionUNet3D,
    Restormer3D,
)
from cdfm_ldct.data.patch_sampler import crop_3d
from cdfm_ldct.doseflow import COORDINATE, INFER_OVERLAP, PATCH_SIZE, _starts, autocast


MODELS = {
    "red_cnn": (REDCNN3D, {}),
    "pdf_style_red_cnn": (PDFREDCNN3D, {}),
    # The legacy constructor's base_channels alias took precedence over dim.
    "restormer": (Restormer3D, {"dim": 32, "slice_batch_size": 4}),
    "amir": (AMIR3D, {"dim": 32, "slice_batch_size": 4}),
    "rddm": (ResidualDiffusionUNet3D, {"objective": "pred_res_noise", "loss_type": "l1"}),
    "corediff": (CoreDiffUNet3D, {"slice_batch_size": 4}),
}


def build_baseline(name, **overrides):
    """Create a baseline with the archived architecture parameters."""
    model_type, defaults = MODELS[name]
    return model_type(**{**defaults, **overrides})


def baseline_loss(model, source, target, dose, region_id, *, iteration=1):
    """Return the model-specific loss on an aligned [B,1,D,H,W] patch batch."""
    if isinstance(model, ResidualDiffusionUNet3D):
        return model.rddm_loss(source, target)
    if isinstance(model, CoreDiffUNet3D):
        return model.corediff_loss(source, target, n_iter=iteration)
    s = COORDINATE.dose_to_s_tensor(dose)
    result = model.denoise(source, s, region_id)
    if isinstance(model, REDCNN3D):
        return F.mse_loss(result, target)
    loss = F.l1_loss(result, target)
    if isinstance(model, AMIR3D) and model.last_aux_loss is not None:
        loss = loss + 0.001 * model.last_aux_loss
    return loss


def load_baseline_weights(model, checkpoint, *, trusted=False):
    """Accept a tensor state dict or an archived EMA checkpoint."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=not trusted)
    if not isinstance(payload, dict):
        raise ValueError("Expected a state dict or a checkpoint containing ema_model.")
    weights = payload.get("ema_model", payload)
    if not isinstance(weights, dict) or not all(torch.is_tensor(p) for p in weights.values()):
        raise ValueError("Expected a tensor-only model state dict or an ema_model entry.")
    model.load_state_dict(weights, strict=True)


@torch.inference_mode()
def restore_baseline(model, source, dose, region_id=0, *, patch_size=PATCH_SIZE,
                     overlap=INFER_OVERLAP, batch_size=1, amp=True):
    """Apply each denoiser at its native step count and average overlapping patches."""
    if source.ndim != 4 or source.shape[0] != 1 or min(source.shape) < 1:
        raise ValueError("Expected a nonempty source volume in [1,D,H,W] order.")
    if not 0 < dose < 1 or len(patch_size) != 3 or min(patch_size) < 1:
        raise ValueError("Specify a dose fraction in (0,1) and positive patch dimensions.")
    if not 0 <= overlap < 1 or batch_size < 1:
        raise ValueError("Invalid overlap or patch batch size.")
    if isinstance(model, REDCNN3D):
        minimum = 1 + sum(m.kernel_size[-1] - 1 for m in
                          (model.conv1, model.conv2, model.conv3, model.conv4, model.conv5))
        if min(patch_size[-2:]) < minimum:
            raise ValueError(f"RED-CNN needs an in-plane patch of at least {minimum} × {minimum}.")
    device = next(model.parameters()).device
    model.eval()
    source = source.to(device=device, dtype=torch.float32)
    summed = torch.zeros_like(source)
    counts = torch.zeros_like(source)
    starts = [
        _starts(n, p, max(1, int(p * (1 - overlap))))
        for n, p in zip(source.shape[-3:], patch_size)
    ]
    locations = product(*starts)
    while group := tuple(islice(locations, batch_size)):
        patches = torch.stack([crop_3d(source, start, patch_size) for start in group])
        s = COORDINATE.dose_to_s_tensor(
            torch.full((len(group),), dose, device=device, dtype=torch.float32))
        region = torch.full((len(group),), region_id, device=device, dtype=torch.long)
        with autocast(device, amp):
            pred = model.denoise(patches, s, region)
        for patch, start in zip(pred.float(), group):
            end = tuple(min(a + p, n) for a, p, n in zip(start, patch_size, source.shape[-3:]))
            roi = (slice(None), *(slice(a, b) for a, b in zip(start, end)))
            valid = (slice(None), *(slice(b - a) for a, b in zip(start, end)))
            summed[roi] += patch[valid]
            counts[roi] += 1
    return summed / counts.clamp_min(1)
