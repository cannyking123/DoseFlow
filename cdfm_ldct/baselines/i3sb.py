"""CT training/inference entry using the official I3SB implementation pieces.

The public I3SB repository ships ImageNet sampling but no medical-data CLI.
This runner adds only paired ``.npy`` input handling and checkpoint plumbing. It
imports the upstream ``Diffusion.q_sample``, ``Diffusion.i3sb_sampling`` and
guided-diffusion ``UNetModel`` directly; the bridge loss and non-Markovian
posterior are therefore the authors' implementations.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset


def _activate_upstream(root: Path) -> None:
    if not (root / "i2sb" / "diffusion.py").is_file() or not (root / "guided_diffusion" / "unet.py").is_file():
        raise ValueError("--external-root must point to an I3SB source checkout.")
    os.chdir(str(root))
    sys.path.insert(0, str(root))


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _read_index(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _iter_index(path: Path) -> Iterator[dict]:
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                name = row.get("name")
                if type(name) is not str or Path(name).name != name or not name.endswith(".npy"):
                    raise ValueError("Each inference index row needs a plain .npy output filename.")
                yield row


def _source_slice_to_model_range(row: dict) -> np.ndarray:
    path = Path(row["input_volume"])
    z = int(row["slice_index"])
    if path.suffix.lower() == ".npy":
        volume = np.load(path, mmap_mode="r")
        if volume.ndim == 4 and volume.shape[0] == 1:
            array = np.asarray(volume[0, z], dtype=np.float32)
        elif volume.ndim == 3:
            array = np.asarray(volume[z], dtype=np.float32)
        else:
            raise ValueError(f"I3SB compact index expects [1,D,H,W] or [D,H,W], got {volume.shape}: {path}")
    else:
        raise ValueError("Convert I3SB source volumes to .npy before inference.")

    mode = str(row.get("source_intensity", "framework_normalized"))
    if mode == "framework_normalized":
        out_min = float(row.get("framework_out_min", -1.0))
        out_max = float(row.get("framework_out_max", 1.0))
        clip_min = float(row.get("framework_clip_min", -1000.0))
        clip_max = float(row.get("framework_clip_max", 2000.0))
        unit = (array - out_min) / max(out_max - out_min, 1.0e-8)
        hu = unit * (clip_max - clip_min) + clip_min
    elif mode == "stored_offset":
        hu = array - float(row.get("storage_offset", 1024.0))
    elif mode == "hu":
        hu = array
    else:
        raise ValueError(f"Unknown I3SB compact-index source_intensity={mode!r}")
    window_min = float(row.get("window_min", -1000.0))
    window_max = float(row.get("window_max", 2000.0))
    unit = (np.clip(hu, window_min, window_max) - window_min) / max(
        window_max - window_min, 1.0e-8
    )
    return (unit * 2.0 - 1.0)[None, ...].astype(np.float32)


def _load_inference_slice(row: dict) -> np.ndarray:
    if "input_volume" in row:
        array = _source_slice_to_model_range(row)
    else:
        array = np.load(row["input"]).astype(np.float32)
    if not np.isfinite(array).all():
        raise FloatingPointError(f"I3SB input contains non-finite values: {row['name']}")
    return array


def _complete_prediction(path: Path, expected_shape: Tuple[int, int]) -> bool:
    if not path.exists():
        return False
    try:
        prediction = np.load(path, mmap_mode="r")
        return (
            tuple(prediction.shape) == tuple(expected_shape)
            and np.issubdtype(prediction.dtype, np.floating)
            and bool(np.isfinite(prediction).all())
        )
    except Exception:
        return False


def _atomic_save(path: Path, array: np.ndarray) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("wb") as stream:
        np.save(stream, array)
    os.replace(temporary, path)


def _row_seed(base_seed: int, name: str) -> int:
    payload = f"i3sb-slice-v1|{int(base_seed)}|{name}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**31)


def _keyed_eta_zero_sampling(
    diffusion: Any,
    steps: Sequence[int],
    pred_x0_fn: Any,
    x1: torch.Tensor,
    seeds: Sequence[int],
) -> torch.Tensor:
    """Run official I3SB posterior calls with a stable seed per input slice.

    The upstream sampler draws noise in its first ``p_posterior`` transition
    even when I3SB ``ita`` is zero. Applying that transition per sample with a
    name-derived seed makes outputs invariant to sharding, skipped completed
    rows, and batch composition while retaining the official posterior.
    """
    if len(seeds) != x1.shape[0]:
        raise ValueError("I3SB keyed sampling requires one seed per batch sample")
    xt = x1.detach().to(diffusion.device)
    reversed_steps = list(steps)[::-1]
    pairs = list(zip(reversed_steps[1:], reversed_steps[:-1]))
    if not pairs:
        raise ValueError("I3SB sampling requires at least two diffusion steps")
    cuda_devices = [xt.device.index if xt.device.index is not None else torch.cuda.current_device()] if xt.is_cuda else []
    for index, (prev_step, step) in enumerate(pairs):
        pred_x0 = pred_x0_fn(xt, step)
        if index == 0:
            transitioned = []
            for sample_index, seed in enumerate(seeds):
                with torch.random.fork_rng(devices=cuda_devices):
                    torch.manual_seed(int(seed))
                    if xt.is_cuda:
                        torch.cuda.manual_seed_all(int(seed))
                    transitioned.append(
                        diffusion.p_posterior(
                            prev_step,
                            step,
                            xt[sample_index : sample_index + 1],
                            pred_x0[sample_index : sample_index + 1],
                            ot_ode=False,
                        )
                    )
            xt = torch.cat(transitioned, dim=0)
        else:
            xt = diffusion.i3sb_p_posterior(
                prev_step,
                step,
                xt,
                x1,
                pred_x0,
                0.0,
            )
    return xt.detach().cpu()


def _sample_inference_batch(
    diffusion: Any,
    steps: Sequence[int],
    pred_x0_fn: Any,
    x1: torch.Tensor,
    *,
    eta: float,
    keyed_sampling: bool,
    seeds: Sequence[int],
) -> np.ndarray:
    if keyed_sampling:
        final = _keyed_eta_zero_sampling(
            diffusion,
            steps,
            pred_x0_fn,
            x1,
            seeds,
        )
        return final.numpy()[:, 0].astype(np.float32)
    xs, _ = diffusion.i3sb_sampling(
        steps,
        pred_x0_fn,
        x1,
        ita=eta,
        mask=None,
        ot_ode=False,
        log_steps=[0],
        verbose=False,
    )
    return xs[:, 0].numpy()[:, 0].astype(np.float32)


def _apply_ema_parameters(model: nn.Module, ema_state: Dict[str, Any]) -> None:
    """Materialize EMA weights once without retaining a second GPU model copy."""
    shadow_params = ema_state.get("shadow_params")
    parameters = list(model.parameters())
    if not isinstance(shadow_params, list) or len(shadow_params) != len(parameters):
        raise ValueError(
            "I3SB EMA state does not match model parameters: "
            f"shadow={len(shadow_params) if isinstance(shadow_params, list) else 'invalid'} "
            f"model={len(parameters)}"
        )
    with torch.no_grad():
        for index, (parameter, shadow) in enumerate(zip(parameters, shadow_params)):
            if tuple(parameter.shape) != tuple(shadow.shape):
                raise ValueError(
                    f"I3SB EMA parameter {index} shape mismatch: "
                    f"model={tuple(parameter.shape)} ema={tuple(shadow.shape)}"
                )
            parameter.copy_(shadow.to(device=parameter.device, dtype=parameter.dtype))


def _iter_batches(rows: Iterable[dict], batch_size: int) -> Iterator[List[dict]]:
    batch: List[dict] = []
    for row in rows:
        batch.append(row)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _stream_pending_rows(
    index_path: Path,
    output_dir: Path,
    *,
    shard_index: int,
    num_shards: int,
    resume_existing: bool,
) -> Tuple[Iterable[dict], int, int, int]:
    """Scan the compact index with a one-byte mask instead of retaining all rows."""
    pending_mask = bytearray()
    assigned = 0
    skipped = 0
    pending = 0
    for index, row in enumerate(_iter_index(index_path)):
        is_assigned = index % num_shards == shard_index
        is_pending = False
        if is_assigned:
            assigned += 1
            expected_shape = tuple(int(value) for value in row["volume_shape"][-2:])
            output_path = output_dir / row["name"]
            if resume_existing and _complete_prediction(output_path, expected_shape):
                skipped += 1
            else:
                pending += 1
                is_pending = True
        pending_mask.append(int(is_pending))

    def iterator() -> Iterator[dict]:
        for index, row in enumerate(_iter_index(index_path)):
            if pending_mask[index]:
                yield row

    return iterator(), assigned, skipped, pending


class PairedSliceDataset(Dataset):
    def __init__(self, rows: List[dict], patch_size: Optional[int]) -> None:
        self.rows = rows
        self.patch_size = patch_size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        x1 = torch.from_numpy(np.load(row["input"]).astype(np.float32))
        x0 = torch.from_numpy(np.load(row["target"]).astype(np.float32))
        if x0.shape != x1.shape or x0.ndim != 3 or x0.shape[0] != 1:
            raise ValueError(f"I3SB expects paired [1,H,W] slices, got {tuple(x1.shape)} and {tuple(x0.shape)}")
        if self.patch_size is not None:
            patch = int(self.patch_size)
            height, width = x0.shape[-2:]
            if height < patch or width < patch:
                raise ValueError(
                    f"I3SB paper uses {patch}x{patch} random crops, but a slice has shape {(height, width)}"
                )
            top = int(torch.randint(0, height - patch + 1, ()).item())
            left = int(torch.randint(0, width - patch + 1, ()).item())
            x0 = x0[:, top : top + patch, left : left + patch]
            x1 = x1[:, top : top + patch, left : left + patch]
        return x0, x1


class ConditionalCTUNet(nn.Module):
    def __init__(self, unet: nn.Module, noise_levels: torch.Tensor) -> None:
        super().__init__()
        self.diffusion_model = unet
        self.register_buffer("noise_levels", noise_levels.float())

    def forward(self, xt: torch.Tensor, steps: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        timestep = self.noise_levels[steps].detach()
        return self.diffusion_model(torch.cat([xt, x1], dim=1), timestep)


def _official_symmetric_betas(interval: int, beta_max: float) -> np.ndarray:
    # Exact make_beta_schedule + symmetric concatenation from i2sb/runner.py.
    betas = (
        torch.linspace(1.0e-4 ** 0.5, (beta_max / interval) ** 0.5, interval, dtype=torch.float64)
        ** 2
    ).numpy()
    return np.concatenate([betas[: interval // 2], np.flip(betas[: interval // 2])])


def _model_config(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "patch_size": int(args.patch_size),
        "model_channels": int(args.model_channels),
        "channel_mults": [float(value) for value in args.channel_mults.split(",")],
        "num_res_blocks": int(args.num_res_blocks),
        "attention_resolutions": [int(value) for value in args.attention_resolutions.split(",")],
        "num_heads": int(args.num_heads),
        "num_head_channels": int(args.num_head_channels),
        "interval": int(args.interval),
        "beta_max": float(args.beta_max),
        "t0": float(args.t0),
        "T": float(args.T),
        "ema": float(args.ema),
    }


def _build_components(config: Dict[str, Any], device: torch.device):
    from guided_diffusion.unet import UNetModel
    from i2sb.diffusion import Diffusion

    patch_size = int(config["patch_size"])
    attention_ds = tuple(patch_size // int(value) for value in config["attention_resolutions"])
    unet = UNetModel(
        image_size=patch_size,
        in_channels=2,
        model_channels=int(config["model_channels"]),
        out_channels=1,
        num_res_blocks=int(config["num_res_blocks"]),
        attention_resolutions=attention_ds,
        dropout=0.0,
        channel_mult=tuple(config["channel_mults"]),
        conv_resample=True,
        dims=2,
        num_classes=None,
        use_checkpoint=False,
        use_fp16=False,
        num_heads=int(config["num_heads"]),
        num_head_channels=int(config["num_head_channels"]),
        num_heads_upsample=-1,
        use_scale_shift_norm=True,
        resblock_updown=True,
        use_new_attention_order=False,
    )
    interval = int(config["interval"])
    noise_levels = torch.linspace(float(config["t0"]), float(config["T"]), interval) * interval
    model = ConditionalCTUNet(unet, noise_levels).to(device)
    diffusion = Diffusion(
        _official_symmetric_betas(interval, float(config["beta_max"])), device
    )
    return model, diffusion


def _next_batch(iterator: Iterable, loader: DataLoader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def _save_checkpoint(
    path: Path,
    iteration: int,
    model: nn.Module,
    ema: Any,
    optimizer: torch.optim.Optimizer,
    config: Dict[str, Any],
) -> None:
    payload = {
        "iteration": int(iteration),
        "net": model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": config,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def run_train(args: argparse.Namespace) -> None:
    from torch_ema import ExponentialMovingAverage

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    rows = _read_index(args.index)
    dataset = PairedSliceDataset(rows, patch_size=args.patch_size)
    loader = DataLoader(
        dataset,
        batch_size=args.microbatch,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    if args.batch_size % args.microbatch != 0:
        raise ValueError("--batch-size must be divisible by --microbatch")
    accumulation = args.batch_size // args.microbatch
    config = _model_config(args)
    model, diffusion = _build_components(config, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    ema = ExponentialMovingAverage(model.parameters(), decay=args.ema)
    ema.to(device)
    start = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=not args.trusted_checkpoint)
        model.load_state_dict(checkpoint["net"])
        ema.load_state_dict(checkpoint["ema"])
        ema.to(device)
        optimizer.load_state_dict(checkpoint["optimizer"])
        start = int(checkpoint.get("iteration", 0))

    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")
    iterator = iter(loader)
    latest = args.checkpoint_dir / "latest.pt"
    for iteration in range(start, args.iterations):
        optimizer.zero_grad()
        running = 0.0
        for _ in range(accumulation):
            (x0, x1), iterator = _next_batch(iterator, loader)
            x0 = x0.to(device, non_blocking=True)
            x1 = x1.to(device, non_blocking=True)
            steps = torch.randint(0, args.interval, (x0.shape[0],), device=device)
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                xt = diffusion.q_sample(steps, x0, x1, ot_ode=False)
                std_fwd = diffusion.get_std_fwd(steps, xdim=x0.shape[1:])
                label = (xt - x0) / std_fwd
                prediction = model(xt, steps, x1)
                loss = F.mse_loss(prediction, label) / accumulation
            scaler.scale(loss).backward()
            running += float(loss.detach())
        scaler.step(optimizer)
        scaler.update()
        ema.update()
        current = iteration + 1
        if current % args.log_every == 0 or current == 1:
            print(f"[I3SB] iteration={current}/{args.iterations} loss={running:.6f}", flush=True)
        if current % args.save_every == 0 or current == args.iterations:
            _save_checkpoint(latest, current, model, ema, optimizer, config)
            _save_checkpoint(
                args.checkpoint_dir / f"iteration_{current:07d}.pt",
                current,
                model,
                ema,
                optimizer,
                config,
            )


@torch.inference_mode()
def run_infer(args: argparse.Namespace) -> None:
    from cdfm_ldct.baselines.i3sb_inference_policy import claim_output_contract

    # Fail before loading weights/CUDA if an old launcher requests NFE140 or
    # attempts to reuse predictions from another inference protocol.
    claim_output_contract(args)
    from i2sb.util import space_indices

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=not args.trusted_checkpoint)
    config = checkpoint["config"]
    model, diffusion = _build_components(config, device)
    model.load_state_dict(checkpoint["net"])
    _apply_ema_parameters(model, checkpoint["ema"])
    del checkpoint
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.requires_grad_(False)
    model.eval()
    disabled_checkpoint_modules = 0
    if args.disable_inference_checkpointing:
        for module in model.modules():
            if (
                module.__class__.__name__ == "AttentionBlock"
                and callable(getattr(module, "_forward", None))
            ):
                module.forward = module._forward
                disabled_checkpoint_modules += 1
                continue
            if bool(getattr(module, "use_checkpoint", False)):
                module.use_checkpoint = False
                disabled_checkpoint_modules += 1
    interval = int(config["interval"])
    if not 0 < args.nfe < interval:
        raise ValueError(f"I3SB requires 0 < nfe < {interval}, got {args.nfe}")
    steps = space_indices(interval, args.nfe + 1)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require 0 <= --shard-index < --num-shards")
    if args.num_shards > 1 and float(args.eta) != 0.0:
        raise ValueError("Sharded I3SB inference is reproducible only with --eta 0")
    if args.keyed_sampling and float(args.eta) != 0.0:
        raise ValueError("--keyed-sampling currently requires --eta 0")

    if args.stream_index:
        rows, assigned, skipped, pending = _stream_pending_rows(
            args.index,
            args.output_dir,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            resume_existing=args.resume_existing,
        )
    else:
        all_rows = list(_iter_index(args.index))
        shard_rows = [
            row
            for index, row in enumerate(all_rows)
            if index % args.num_shards == args.shard_index
        ]
        pending_rows: List[dict] = []
        skipped = 0
        for row in shard_rows:
            expected_shape = tuple(int(value) for value in row["volume_shape"][-2:])
            output_path = args.output_dir / row["name"]
            if args.resume_existing and _complete_prediction(output_path, expected_shape):
                skipped += 1
            else:
                pending_rows.append(row)
        rows = iter(pending_rows)
        assigned = len(shard_rows)
        pending = len(pending_rows)
    print(
        f"[I3SB] infer shard={args.shard_index + 1}/{args.num_shards} "
        f"assigned={assigned} skipped={skipped} pending={pending} "
        f"batch_size={args.batch_size} nfe={args.nfe} eta={args.eta:g} "
        f"amp={int(args.amp)} "
        f"disabled_checkpoint_modules={disabled_checkpoint_modules} "
        f"keyed_sampling={int(args.keyed_sampling)} stream_index={int(args.stream_index)} "
        "ema_mode=materialized",
        flush=True,
    )

    started = time.perf_counter()
    completed = 0

    for candidate_rows in _iter_batches(rows, args.batch_size):
        grouped: Dict[Tuple[int, ...], List[Tuple[dict, np.ndarray]]] = defaultdict(list)
        for row in candidate_rows:
            array = _load_inference_slice(row)
            grouped[tuple(array.shape)].append((row, array))

        for items in grouped.values():
            batch_rows = [item[0] for item in items]
            arrays = [item[1] for item in items]
            x1 = torch.from_numpy(np.stack(arrays, axis=0)).to(device)

            def pred_x0_fn(xt: torch.Tensor, step: int) -> torch.Tensor:
                step_batch = torch.full((xt.shape[0],), step, device=device, dtype=torch.long)
                with torch.cuda.amp.autocast(
                    enabled=args.amp and device.type == "cuda"
                ):
                    prediction = model(xt, step_batch, x1)
                std_fwd = diffusion.get_std_fwd(step_batch, xdim=xt.shape[1:])
                pred_x0 = xt - std_fwd * prediction
                return pred_x0.clamp(-1.0, 1.0) if args.clip_denoise else pred_x0

            # Calls the official non-Markovian posterior implementation. A
            # single log step retains only the final reconstruction.
            predictions = _sample_inference_batch(
                diffusion,
                steps,
                pred_x0_fn,
                x1,
                eta=args.eta,
                keyed_sampling=args.keyed_sampling,
                seeds=[_row_seed(args.seed, row["name"]) for row in batch_rows],
            )
            for row, prediction in zip(batch_rows, predictions):
                if not np.isfinite(prediction).all():
                    raise FloatingPointError(
                        f"I3SB prediction contains non-finite values: {row['name']}"
                    )
                _atomic_save(args.output_dir / row["name"], prediction)
                completed += 1

        if completed and (
            completed % max(1, args.progress_every) < len(candidate_rows)
            or completed == pending
        ):
            elapsed = max(time.perf_counter() - started, 1.0e-8)
            speed = completed / elapsed
            eta_seconds = (pending - completed) / max(speed, 1.0e-8)
            print(
                f"[I3SB] shard={args.shard_index + 1}/{args.num_shards} "
                f"completed={completed}/{pending} speed={speed:.4f} slice/s "
                f"eta_hours={eta_seconds / 3600.0:.2f}",
                flush=True,
            )
    print(
        f"[I3SB] INFERENCE COMPLETE shard={args.shard_index + 1}/{args.num_shards} "
        f"written={completed} skipped={skipped}",
        flush=True,
    )


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--interval", type=int, default=1000)
    parser.add_argument("--beta-max", type=float, default=0.3)
    parser.add_argument("--t0", type=float, default=1.0e-4)
    parser.add_argument("--T", type=float, default=1.0)
    parser.add_argument("--model-channels", type=int, default=128)
    parser.add_argument("--channel-mults", default="1,1,2,3,4")
    parser.add_argument("--num-res-blocks", type=int, default=2)
    parser.add_argument("--attention-resolutions", default="32,16,8")
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-head-channels", type=int, default=64)


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True)

    train = subparsers.add_parser("train")
    train.add_argument("--external-root", type=Path, required=True)
    train.add_argument("--index", type=Path, required=True)
    train.add_argument("--checkpoint-dir", type=Path, required=True)
    train.add_argument("--device", default="cuda")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--microbatch", type=int, default=1)
    train.add_argument("--num-workers", type=int, default=4)
    train.add_argument("--iterations", type=int, default=200000)
    train.add_argument("--lr", type=float, default=8.0e-5)
    train.add_argument("--ema", type=float, default=0.99)
    train.add_argument("--save-every", type=int, default=5000)
    train.add_argument("--log-every", type=int, default=50)
    train.add_argument("--resume", type=Path)
    train.add_argument("--trusted-checkpoint", action="store_true", help="Allow legacy loading only for trusted weights.")
    train.add_argument("--amp", action="store_true")
    _add_model_args(train)

    infer = subparsers.add_parser("infer")
    infer.add_argument("--external-root", type=Path, required=True)
    infer.add_argument("--index", type=Path, required=True)
    infer.add_argument("--checkpoint", type=Path, required=True)
    infer.add_argument("--trusted-checkpoint", action="store_true", help="Allow legacy loading only for trusted weights.")
    infer.add_argument("--output-dir", type=Path, required=True)
    infer.add_argument("--device", default="cuda")
    infer.add_argument("--seed", type=int, default=42)
    infer.add_argument("--nfe", type=int, default=25)
    infer.add_argument("--eta", type=float, default=0.0)
    infer.add_argument("--clip-denoise", action="store_true")
    infer.add_argument("--amp", action="store_true")
    infer.add_argument("--disable-inference-checkpointing", action="store_true")
    infer.add_argument("--batch-size", type=int, default=1)
    infer.add_argument("--resume-existing", action="store_true")
    infer.add_argument("--progress-every", type=int, default=50)
    infer.add_argument("--shard-index", type=int, default=0)
    infer.add_argument("--num-shards", type=int, default=1)
    infer.add_argument("--keyed-sampling", action="store_true")
    infer.add_argument("--stream-index", action="store_true")

    args = parser.parse_args()
    args.external_root = args.external_root.resolve()
    if args.mode == "train":
        args.index = args.index.resolve()
        args.checkpoint_dir = args.checkpoint_dir.resolve()
        if args.resume:
            args.resume = args.resume.resolve()
    else:
        args.index = args.index.resolve()
        args.checkpoint = args.checkpoint.resolve()
        args.output_dir = args.output_dir.resolve()
        from cdfm_ldct.baselines.i3sb_inference_policy import require_nfe25
        require_nfe25(args.nfe)
    _activate_upstream(args.external_root)
    _seed_everything(args.seed)
    if args.mode == "train":
        run_train(args)
    else:
        run_infer(args)


if __name__ == "__main__":
    main()
