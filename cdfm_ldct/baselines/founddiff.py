"""CT inference adapter for a user-supplied upstream FoundDiff checkout."""

import argparse
from contextlib import contextmanager
from importlib import import_module
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from cdfm_ldct.data.volumes import load_volume


def _center_fit(image, height, width):
    """Center crop or zero pad without interpolation."""
    h, w = image.shape[-2:]
    result = image.new_zeros((*image.shape[:-2], height, width))
    sy, sx = max((h - height) // 2, 0), max((w - width) // 2, 0)
    dy, dx = max((height - h) // 2, 0), max((width - w) // 2, 0)
    nh, nw = min(h, height), min(w, width)
    result[..., dy:dy + nh, dx:dx + nw] = image[..., sy:sy + nh, sx:sx + nw]
    return result


@torch.inference_mode()
def restore_volume(diffusion, source, device, image_size=256):
    """Run FoundDiff slice-wise with its [0,1] interface; return normalized CT."""
    if source.ndim != 4 or source.shape[0] != 1 or min(source.shape) < 1:
        raise ValueError("Expected a nonempty source volume in [1,D,H,W] order.")
    if image_size < 8 or image_size % 8:
        raise ValueError("FoundDiff image size must be a positive multiple of eight.")
    d, h, w = source.shape[-3:]
    out = []
    for z in range(d):
        hu = (source[:, z:z + 1] + 1.0).div(2.0).mul(3000.0).sub(1000.0)
        stored = _center_fit(hu + 1024.0, image_size, image_size)
        x = ((stored - 1024.0 + 1000.0) / 3000.0).clamp(0.0, 1.0).to(device)
        y = diffusion.sample([x], batch_size=1, last=True)[-1]
        if y.shape != x.shape or not torch.isfinite(y).all():
            raise ValueError("FoundDiff returned an invalid 2D prediction.")
        restored_hu = (y.float() * 3000.0 - 1000.0).clamp(-1000.0, 2000.0)
        out.append(_center_fit(((restored_hu + 1000.0) / 3000.0) * 2.0 - 1.0, h, w).cpu())
    return torch.cat(out, dim=1)


@contextmanager
def _local_clip_weights(backend, daclip, dose_clip, rn50):
    """Supply local assets for both the original and CT-adapted constructors."""
    old_cwd = Path.cwd()
    keys = ("FOUNDDIFF_DOSE_CLIP", "FOUNDDIFF_CLIP_ROOT", "FOUNDDIFF_USE_LPIPS")
    previous = {key: os.environ.get(key) for key in keys}
    load_dadiff, load_daclip, lpips = backend.load, daclip.load, backend.lpips

    def local(loader):
        return lambda name, *args, **kwargs: loader(str(rn50) if name == "RN50" else name, *args, **kwargs)

    with TemporaryDirectory(prefix="doseflow-founddiff-") as name:
        run = Path(name)
        (run / "Dose-CLIP.pth").symlink_to(dose_clip)
        try:
            os.chdir(run)
            os.environ.update(FOUNDDIFF_DOSE_CLIP=str(dose_clip),
                              FOUNDDIFF_CLIP_ROOT=str(rn50.parent), FOUNDDIFF_USE_LPIPS="0")
            backend.load, daclip.load = local(load_dadiff), local(load_daclip)
            # Perceptual loss is not used by the published sampling path.
            backend.lpips = SimpleNamespace(LPIPS=lambda **_: nn.Identity())
            yield
        finally:
            os.chdir(old_cwd)
            backend.load, daclip.load, backend.lpips = load_dadiff, load_daclip, lpips
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def load_founddiff(upstream, checkpoint, dose_clip, clip_weights, device, *, image_size=256, seed=10,
                   trusted=False):
    """Load the paper-style two-step EMA sampler from local, trusted sources."""
    if not trusted:
        raise ValueError("FoundDiff upstream loads legacy assets; authorize only trusted local files.")
    if image_size < 8 or image_size % 8:
        raise ValueError("FoundDiff image size must be a positive multiple of eight.")
    upstream, checkpoint, dose_clip, clip_weights = (
        Path(path).resolve(strict=True) for path in (upstream, checkpoint, dose_clip, clip_weights))
    if not all(path.is_file() for path in
               (upstream / "src" / "DADiff.py", upstream / "src" / "DACLIP.py",
                checkpoint, dose_clip, clip_weights)):
        raise ValueError("Provide a FoundDiff checkout and three local checkpoint files.")
    # Import the optional upstream code only in this runner, never in DoseFlow's CLI.
    sys.path.insert(0, str(upstream))
    try:
        backend = import_module("src.DADiff")
        daclip = import_module("src.DACLIP")
    finally:
        sys.path.remove(str(upstream))
    if not Path(backend.__file__).resolve().is_relative_to(upstream):
        raise RuntimeError("Imported FoundDiff does not match the requested source checkout.")
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    with _local_clip_weights(backend, daclip, dose_clip, clip_weights):
        unet = backend.UnetRes(dim=64, dim_mults=(1, 2, 4, 8), num_unet=1,
                               condition=True, input_condition=False,
                               objective="pred_res", test_res_or_noise="res")
        diffusion = backend.ResidualDiffusion(
            unet, image_size=image_size, timesteps=1000, sampling_timesteps=2,
            objective="pred_res", loss_type="l2", condition=True, sum_scale=0.01,
            input_condition=False, input_condition_mask=False, test_res_or_noise="res")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    prefix = "ema_model."
    if not isinstance(payload, dict) or not isinstance(payload.get("ema"), dict):
        raise ValueError("Expected the original FoundDiff checkpoint format with an EMA entry.")
    ema = {key[len(prefix):]: value for key, value in payload["ema"].items()
           if key.startswith(prefix) and not key.startswith(prefix + "perceploss.")}
    if not ema:
        raise ValueError("No FoundDiff EMA model tensors were found.")
    diffusion.load_state_dict(ema, strict=True)
    diffusion.init()
    return diffusion.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dose-clip", required=True)
    parser.add_argument("--clip-weights", required=True)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scale", choices=("normalized", "hu"), default="normalized")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--trusted-checkpoint", action="store_true",
                        help="Explicitly trust the upstream code and all three supplied weights.")
    args = parser.parse_args()
    if args.output.suffix != ".npy" or args.output.exists():
        parser.error("Choose a new .npy output file.")
    source = load_volume(args.source, args.scale)
    model = load_founddiff(args.upstream, args.checkpoint, args.dose_clip, args.clip_weights,
                           args.device, image_size=args.image_size, seed=args.seed,
                           trusted=args.trusted_checkpoint)
    pred = restore_volume(model, source, args.device, args.image_size)[0].numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as file:
        np.save(file, pred, allow_pickle=False)


if __name__ == "__main__":
    main()
