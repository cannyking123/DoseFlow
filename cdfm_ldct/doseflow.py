"""Paper model, training objective and Heun solver."""

from contextlib import nullcontext
from itertools import product

import torch
import torch.nn.functional as F

from cdfm_ldct.data.patch_sampler import crop_3d
from cdfm_ldct.flow.coordinates import DoseCoordinate
from cdfm_ldct.flow.solvers import heun_step
from cdfm_ldct.models.enhanced_continuous_flow import A2GlobalContextDoseFlowUNet3D
from cdfm_ldct.models.privileged_multidose_flow import PrivilegedMultiDoseFlowUNet3D
from cdfm_ldct.models.unet3d_velocity import DoseFlowUNet3D

TRAIN_DOSES = (0.10, 0.17, 0.25, 0.50)
MAIN_DOSES = (0.05, 0.10, 0.13, 0.17, 0.20, 0.25, 0.33, 0.50)
EXTRA_DOSES = (0.06, 0.07, 0.08, 0.09, 0.11, 0.14, 0.15, 0.18, 0.22, 0.28,
               0.30, 0.40, 0.45, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90, 0.95)
REGIONS = {"chest": 0, "abdomen": 1}
COORDINATE = DoseCoordinate(dose_min=0.10)
PATCH_SIZE = (48, 64, 64)
INFER_OVERLAP = 0.25


def build_model(variant, pretraining=False, finetuning=False):
    kwargs = dict(in_channels=1, out_channels=1, base_channels=32,
                  channel_mults=(1, 2, 4, 8), num_res_blocks=2, num_regions=2,
                  region_embed_dim=16, time_embed_dim=32, cond_dim=64,
                  dropout=0.0, global_context_reduction=4)
    if variant == "s":
        if pretraining:
            return DoseFlowUNet3D(**kwargs)
        return A2GlobalContextDoseFlowUNet3D(
            **kwargs, new_module_lr_scale=2.0 if finetuning else 1.0,
            backbone_freeze_steps=500 if finetuning else 0,
        )
    if variant == "m":
        return PrivilegedMultiDoseFlowUNet3D(
            **kwargs, privileged_dose_min=0.1,
            privileged_dose_embed_dim=32, privileged_attention_hidden_dim=64,
            new_module_lr_scale=1.0,
        )
    raise ValueError("variant must be 's' or 'm'")


def model_is_multidose(model):
    return isinstance(model, PrivilegedMultiDoseFlowUNet3D)


def autocast(device, amp):
    return torch.autocast("cuda", dtype=torch.float16, enabled=amp) if device.type == "cuda" else nullcontext()


def conditioned_field(model, bank=None, bank_doses=None):
    if bank is None:
        if model_is_multidose(model):
            raise ValueError("DoseFlow-M requires aligned auxiliary CTs. Use DoseFlow-S for a single input.")
        return model
    if not model_is_multidose(model) or bank_doses is None:
        raise ValueError("Auxiliary CTs and their actual doses are only accepted together for DoseFlow-M.")
    kwargs = model.precompute_privileged_conditioning(bank, bank_doses)

    def field(state, s, region):
        return model(state, s, region, **kwargs)

    return field


def integrate(field, x, s_start, region, steps=4):
    """Solve dZ/ds = v from the source coordinate down to zero."""
    if steps < 1:
        raise ValueError("Heun requires at least one step.")
    s_end = torch.zeros_like(s_start)
    for i in range(steps):
        s = s_start + (s_end - s_start) * (i / steps)
        s_next = s_start + (s_end - s_start) * ((i + 1) / steps)
        x = heun_step(field, x, s, s_next, region)
    return x


def joint_loss(model, source, target, dose, region, bank=None, bank_doses=None, progress=None):
    """Unweighted flow-matching MSE plus L1 at the four-step Heun endpoint."""
    field = conditioned_field(model, bank, bank_doses)
    s_start = COORDINATE.dose_to_s_tensor(dose)
    if progress is None:
        progress = torch.rand((source.shape[0],), device=source.device)
    weight = progress.view(-1, 1, 1, 1, 1)
    state = (1.0 - weight) * source + weight * target
    s = (1.0 - progress) * s_start + progress * torch.zeros_like(s_start)
    interval = (-s_start).clamp(max=-1e-6).view(-1, 1, 1, 1, 1)
    velocity_target = (target - source) / interval
    fm = F.mse_loss(field(state, s, region), velocity_target)
    reconstruction = F.l1_loss(integrate(field, source, s_start, region, steps=4), target)
    return fm, reconstruction


def _starts(dim, patch, stride):
    if dim <= patch:
        return [0]
    starts = list(range(0, dim - patch + 1, stride))
    if starts[-1] != dim - patch:
        starts.append(dim - patch)
    return starts


@torch.inference_mode()
def restore(model, source, dose, region, auxiliaries=(), steps=4,
            patch_size=PATCH_SIZE, overlap=INFER_OVERLAP, amp=True):
    """Whole-volume inference via uniformly averaged, overlapping 3D patches.

    source and each auxiliary tensor are channel-first [1,D,H,W]. Auxiliaries
    must be ordered pairs (dose, aligned image) selected upstream.
    """
    if not 0.0 < dose < 1.0 or region not in REGIONS:
        raise ValueError("Provide a relative dose in (0, 1) and a known anatomical region.")
    if source.ndim != 4 or source.shape[0] != 1 or min(source.shape) < 1:
        raise ValueError("Expected a nonempty CT in [1,D,H,W] order.")
    if any(x.shape != source.shape for _, x in auxiliaries):
        raise ValueError("Source and auxiliary CT shapes must match.")
    if not 0 <= overlap < 1 or len(patch_size) != 3 or min(patch_size) < 1:
        raise ValueError("Invalid sliding window parameters.")
    model.eval()
    device = next(model.parameters()).device
    source = source.to(device=device, dtype=torch.float32)
    auxiliaries = tuple((d, x.to(device=device, dtype=torch.float32)) for d, x in auxiliaries)
    s = COORDINATE.dose_to_s_tensor(torch.tensor([dose], device=device))
    reg = torch.tensor([REGIONS[region]], device=device)
    doses = torch.tensor([[d for d, _ in auxiliaries]], device=device) if auxiliaries else None
    starts = [_starts(n, p, max(1, int(p * (1 - overlap))))
              for n, p in zip(source.shape[-3:], patch_size)]
    summed, count = torch.zeros_like(source), torch.zeros_like(source)
    for start in product(*starts):
        x = crop_3d(source, start, patch_size).unsqueeze(0)
        bank = (torch.stack([crop_3d(a, start, patch_size) for _, a in auxiliaries]).unsqueeze(0)
                if auxiliaries else None)
        with autocast(device, amp):
            field = conditioned_field(model, bank, doses)
            result = integrate(field, x, s, reg, steps)[0].float()
        end = tuple(min(a + p, n) for a, p, n in zip(start, patch_size, source.shape[-3:]))
        valid = tuple(slice(0, b - a) for a, b in zip(start, end))
        roi = (slice(None), *(slice(a, b) for a, b in zip(start, end)))
        summed[roi] += result[(slice(None), *valid)]
        count[roi] += 1
    return summed / count.clamp_min(1.0)
