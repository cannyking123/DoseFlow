"""Run a local comparison model or score its saved output."""

import argparse
from pathlib import Path

import numpy as np

from cdfm_ldct.baselines.native import MODELS, build_baseline, load_baseline_weights, restore_baseline
from cdfm_ldct.data.volumes import load_volume
from cdfm_ldct.doseflow import REGIONS, PATCH_SIZE, INFER_OVERLAP
from cdfm_ldct.metrics.scoring import score_volume
from cdfm_ldct.train import configure_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=tuple(MODELS), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Optional paired volume for PSNR and SSIM.")
    parser.add_argument("--dose", type=float, required=True)
    parser.add_argument("--region", choices=tuple(REGIONS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--scale", choices=("hu", "normalized"), default="normalized")
    parser.add_argument("--patch-size", nargs=3, type=int, default=PATCH_SIZE)
    parser.add_argument("--overlap", type=float, default=INFER_OVERLAP)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--trusted-checkpoint", action="store_true",
                        help="Allow legacy loading only for your trusted weights.")
    args = parser.parse_args()
    if args.output.suffix != ".npy" or args.output.exists():
        parser.error("Choose a new .npy output file.")
    device, amp = configure_device(args.device, not args.no_amp)
    model = build_baseline(args.method)
    load_baseline_weights(model, args.checkpoint, trusted=args.trusted_checkpoint)
    x = load_volume(args.source, args.scale)
    y = restore_baseline(model.to(device), x, args.dose, REGIONS[args.region],
                         patch_size=args.patch_size, overlap=args.overlap,
                         batch_size=args.batch_size, amp=amp).cpu()
    if args.reference is not None:
        import json

        print(json.dumps(score_volume(y, load_volume(args.reference, args.scale)), indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as file:
        np.save(file, y[0].numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
