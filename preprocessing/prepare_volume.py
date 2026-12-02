"""Resample CT to 256 x 256 in-plane and export a normalized ZYX array."""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-grid", type=Path,
                        help="Matched standard-dose NIfTI, to use one grid for the entire case.")
    parser.add_argument("--keep-grid", action="store_true",
                        help="Skip resampling if the image is already on the aligned grid.")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npy" or args.output.exists():
        parser.error("provide a new .npy output path")
    if args.keep_grid and args.reference_grid is not None:
        parser.error("--keep-grid cannot be combined with --reference-grid")
    image = sitk.ReadImage(str(args.input), sitk.sitkFloat32)
    if image.GetDimension() != 3:
        parser.error("expected a 3D image")
    if not args.keep_grid:
        grid = sitk.ReadImage(str(args.reference_grid)) if args.reference_grid else image
        if grid.GetDimension() != 3:
            parser.error("expected a 3D reference grid")
        x, y, z = grid.GetSize()
        sx, sy, sz = grid.GetSpacing()
        image = sitk.Resample(image, [256, 256, z], sitk.Transform(), sitk.sitkLinear,
                              grid.GetOrigin(), [sx * x / 256, sy * y / 256, sz],
                              grid.GetDirection(), -1000.0, sitk.sitkFloat32)
    values = sitk.GetArrayFromImage(image)
    if not np.isfinite(values).all():
        raise ValueError("Input CT contains NaN/Inf.")
    values = (np.clip(values, -1000.0, 2000.0) + 1000.0) / 1500.0 - 1.0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.save(f, values.astype(np.float32, copy=False), allow_pickle=False)


if __name__ == "__main__":
    main()
