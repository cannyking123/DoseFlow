"""Train the two paper architectures from scratch with EMA validation."""

import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from cdfm_ldct.data.volumes import TrainingPatches, load_cases, load_volume, seed_worker, validate_disjoint
from cdfm_ldct.doseflow import TRAIN_DOSES, autocast, build_model, joint_loss, restore
from cdfm_ldct.engine.ema import EMA
from cdfm_ldct.metrics.scoring import score_volume


def configure_device(device, amp, seed=42):
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use a CPU or CUDA device.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA not available; select --device cpu for a small test.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    return device, amp and device.type == "cuda"


def learning_rate(step, total, warmup=1000, base=1e-4, minimum=2e-5):
    warmup = min(warmup, total)
    if step <= warmup:
        return base * step / warmup
    phase = (step - warmup) / (total - warmup)
    return minimum + (base - minimum) * (1 + math.cos(math.pi * phase)) * 0.5


def validate(model, cases, variant, scale, patch_size, amp):
    # Checkpoint selection for M uses all four doses, unlike held-out testing.
    steps = 12 if variant == "s" else 4
    psnr_values = []
    for case in cases:
        reference = load_volume(case.reference, scale)
        missing = set(TRAIN_DOSES) - set(case.doses)
        if missing:
            raise ValueError(f"Validation case {case.case_id!r} is missing doses {sorted(missing)}.")
        bank = tuple((d, load_volume(case.doses[d], scale)) for d in TRAIN_DOSES) if variant == "m" else ()
        sources = dict(bank)
        for d in TRAIN_DOSES:
            x = sources[d] if d in sources else load_volume(case.doses[d], scale)
            y = restore(model, x, d, case.region, bank, steps=steps, patch_size=patch_size, amp=amp).cpu()
            psnr_values.append(score_volume(y, reference, only_psnr=True)["psnr"])
    return math.fsum(psnr_values) / len(psnr_values)


def run(args):
    if min(args.iterations, args.batch_size, args.accumulate, args.validate_every) < 1 or args.workers < 0:
        raise ValueError("Training counts must be positive; workers may be zero.")
    if min(args.patch_size) < 8:
        raise ValueError("Training patches must be at least 8 voxels on each axis.")
    finetuning = args.recipe == "finetune"
    pretraining = args.recipe == "pretrain"
    if args.variant == "m" and args.recipe != "scratch":
        raise ValueError("The warm-start recipe is for the single-input model only.")
    if bool(args.init_backbone) != finetuning:
        raise ValueError("--recipe finetune requires --init-backbone; other recipes do not use it.")
    device, amp = configure_device(args.device, not args.no_amp)
    train = load_cases(args.train_manifest)
    val = load_cases(args.val_manifest) if args.val_manifest else None
    if val is not None:
        validate_disjoint(train, val)
    dataset = TrainingPatches(train, args.variant, args.scale, patch_size=args.patch_size)
    worker_options = dict(persistent_workers=True, prefetch_factor=4) if args.workers else {}
    loader = DataLoader(dataset, args.batch_size, shuffle=True, num_workers=args.workers,
                        worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(42),
                        pin_memory=device.type == "cuda", **worker_options)
    model = build_model(args.variant, pretraining=pretraining, finetuning=finetuning)
    if finetuning:
        from cdfm_ldct.cli import checkpoint_state
        state = checkpoint_state(args.init_backbone, "s", args.trusted_checkpoint)
        incompatible = model.load_state_dict(state, strict=False)
        model.validate_initialization_keys(incompatible.missing_keys, incompatible.unexpected_keys)
    model = model.to(device)
    ema = EMA(model, momentum=0.999)
    groups = model.training_parameter_groups() if hasattr(model, "training_parameter_groups") else model.parameters()
    optimizer = torch.optim.AdamW(groups, lr=1e-4, weight_decay=0.01, foreach=True)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    directory = Path(args.output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    batches = iter(loader)
    best = -math.inf
    model.train()
    successful = 0
    for step in range(1, args.iterations + 1):
        schedule = {"warmup": 500, "base": 2e-5, "minimum": 2e-6} if finetuning else {}
        lr = learning_rate(step, args.iterations, **schedule)
        for group in optimizer.param_groups:
            active = step > int(group.get("freeze_until", 0))
            group["lr"] = lr * float(group.get("lr_scale", 1.0)) if active else 0.0
            for parameter in group["params"]:
                parameter.requires_grad_(active)
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.accumulate):
            try:
                batch = next(batches)
            except StopIteration:
                batches = iter(loader)
                batch = next(batches)
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with autocast(device, amp):
                fm, endpoint = joint_loss(model, **batch)
            scaler.scale((fm + endpoint) / args.accumulate).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not amp)
        before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= before:
            ema.update(model)
            successful += 1
        if step % 10 == 0 or step == 1:
            print(f"iteration={step} successful={successful} lr={lr:.3g} "
                  f"fm={fm.item():.6f} endpoint={endpoint.item():.6f}", flush=True)
        due = step % args.validate_every == 0 or step == args.iterations
        if due:
            payload = {"ema_model": ema.model.state_dict(), "variant": args.variant, "recipe": args.recipe,
                       "iteration": step, "updates_succeeded": successful}
            if val is not None:
                score = validate(ema.model, val, args.variant, args.scale, args.patch_size, amp)
                print(f"iteration={step} validation_psnr={score:.6f}", flush=True)
                if score > best:
                    best = score
                    torch.save({**payload, "validation_psnr": score}, directory / "best.pt")
            if step == args.iterations:
                torch.save(payload, directory / "last.pt")
