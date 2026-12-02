"""Single-case inference, benchmark scoring and training entry points."""

import argparse
import csv
from itertools import groupby
import math
from pathlib import Path
import pickle
import sys

import numpy as np
import torch

from cdfm_ldct.data.volumes import load_cases, load_volume, select_auxiliary
from cdfm_ldct.doseflow import EXTRA_DOSES, MAIN_DOSES, PATCH_SIZE, REGIONS, build_model, restore
from cdfm_ldct.metrics.scoring import score_volume
from cdfm_ldct.train import configure_device, run as train_run


def checkpoint_state(path, variant, trusted=False):
    # Unrestricted checkpoint loading requires explicit opt-in.
    try:
        payload = torch.load(path, map_location="cpu", weights_only=not trusted)
    except pickle.UnpicklingError as exc:
        raise ValueError(
            "Cannot read this checkpoint with weights-only loading. If it is "
            "your trusted original training checkpoint, use --trusted-checkpoint."
        ) from exc
    if not isinstance(payload, dict) or payload.get("variant", variant) != variant:
        raise ValueError("Unexpected checkpoint format or model variant.")
    state = payload.get("ema_model", payload)
    if not isinstance(state, dict) or not all(torch.is_tensor(v) for v in state.values()):
        raise ValueError("Expected an EMA state dict or a checkpoint containing ema_model.")
    return state


def load_model(path, variant, device, trusted=False):
    state = checkpoint_state(path, variant, trusted)
    model = build_model(variant)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def _predict(args, model, source_path, dose, region, bank, amp):
    x = load_volume(source_path, args.scale)
    selection = select_auxiliary(dose, bank, source_path) if args.variant == "m" else []
    auxiliaries = [(d, load_volume(path, args.scale)) for d, path in selection]
    return restore(model, x, dose, region, auxiliaries, patch_size=args.patch_size, amp=amp).cpu()


def infer(args):
    device, amp = configure_device(args.device, not args.no_amp)
    if not 0 < args.dose < 1:
        raise ValueError("Dose must be a fraction in (0, 1).")
    if args.variant == "s" and args.aux:
        raise ValueError("DoseFlow-S does not accept auxiliary inputs.")
    bank = {}
    for dose_arg, path in args.aux or []:
        d = float(dose_arg)
        if not 0 < d < 1 or d in bank:
            raise ValueError("Provide distinct low-dose fractions for auxiliary images.")
        bank[d] = Path(path)
    output = Path(args.output)
    if output.suffix.lower() != ".npy" or output.exists():
        raise ValueError("Specify a new .npy output file.")
    model = load_model(args.checkpoint, args.variant, device, args.trusted_checkpoint)
    result = _predict(args, model, Path(args.source), args.dose, args.region, bank, amp)[0].numpy()
    if args.output_scale == "hu":
        result = (result + 1.0) * 1500.0 - 1000.0
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.save(stream, result, allow_pickle=False)


def benchmark(args):
    device, amp = configure_device(args.device, not args.no_amp)
    cases = load_cases(args.manifest)
    doses = {"main8": MAIN_DOSES, "extra20": EXTRA_DOSES,
             "all28": tuple(sorted(MAIN_DOSES + EXTRA_DOSES))}.get(args.dose_set)
    if doses is not None:
        for case in cases:
            if missing := set(doses) - set(case.doses):
                raise ValueError(f"Case {case.case_id!r} lacks requested doses: {sorted(missing)}")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    model = load_model(args.checkpoint, args.variant, device, args.trusted_checkpoint)
    rows = []
    columns = ["case_id", "region", "dose", "psnr", "ssim", "mae_hu", "rmse_hu"]
    with (output / "per_case_dose.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        for case in cases:
            if not case.doses:
                raise ValueError(f"Case {case.case_id!r} has no source volumes.")
            ref = load_volume(case.reference, args.scale)
            for dose in doses if doses is not None else sorted(case.doses):
                y = _predict(args, model, case.doses[dose], dose, case.region, case.doses, amp)
                row = {"case_id": case.case_id, "region": case.region, "dose": dose,
                       **score_volume(y, ref)}
                rows.append(row)
                writer.writerow(row)
                f.flush()
    with (output / "mean_by_region_dose.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, ["region", "dose", "count", *columns[3:]])
        writer.writeheader()
        def key(row):
            return row["region"], row["dose"]
        for (region, dose), group in groupby(sorted(rows, key=key), key=key):
            group = list(group)
            writer.writerow({"region": region, "dose": dose, "count": len(group),
                             **{k: math.fsum(row[k] for row in group) / len(group) for k in columns[3:]}})


def _common(parser, checkpoint=False):
    parser.add_argument("--variant", choices=("s", "m"), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--scale", choices=("normalized", "hu"), default="normalized",
                        help="Intensity convention for all input volumes.")
    parser.add_argument("--patch-size", nargs=3, type=int, default=PATCH_SIZE, metavar=("D", "H", "W"))
    if checkpoint:
        parser.add_argument("--checkpoint", required=True)
        parser.add_argument("--trusted-checkpoint", action="store_true",
                            help="Allow legacy pickle loading ONLY for your trusted checkpoint.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="DoseFlow low-dose CT denoising")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train from scratch with optional full-volume validation.")
    _common(training)
    training.add_argument("--train-manifest", required=True)
    training.add_argument("--val-manifest")
    training.add_argument("--output-dir", required=True)
    training.add_argument("--iterations", type=int, default=50_000)
    training.add_argument("--workers", type=int, default=4)
    training.add_argument("--batch-size", type=int, default=1)
    training.add_argument("--accumulate", type=int, default=4)
    training.add_argument("--validate-every", type=int, default=5000)
    training.add_argument("--recipe", choices=("scratch", "pretrain", "finetune"), default="scratch")
    training.add_argument("--init-backbone")
    training.add_argument("--trusted-checkpoint", action="store_true",
                          help="Allow legacy pickle loading of your trusted initialization checkpoint.")
    training.set_defaults(func=train_run)
    inference = commands.add_parser("infer", help="Restore one aligned CT volume.")
    _common(inference, checkpoint=True)
    inference.add_argument("--source", required=True)
    inference.add_argument("--dose", required=True, type=float)
    inference.add_argument("--region", required=True, choices=tuple(REGIONS))
    inference.add_argument("--aux", nargs=2, action="append", metavar=("DOSE", "NPY"))
    inference.add_argument("--output", required=True)
    inference.add_argument("--output-scale", choices=("normalized", "hu"), default="normalized")
    inference.set_defaults(func=infer)
    scoring = commands.add_parser("benchmark", help="Save paired-volume PSNR/SSIM and region-dose means.")
    _common(scoring, checkpoint=True)
    scoring.add_argument("--manifest", required=True)
    scoring.add_argument("--dose-set", choices=("manifest", "main8", "extra20", "all28"),
                         default="manifest")
    scoring.add_argument("--output-dir", required=True)
    scoring.set_defaults(func=benchmark)
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"doseflow: {exc}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
