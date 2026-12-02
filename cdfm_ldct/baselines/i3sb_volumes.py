"""Prepare and reassemble I3SB slices from DoseFlow-style CT manifests."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np

from cdfm_ldct.baselines.i3sb import _iter_index, _source_slice_to_model_range
from cdfm_ldct.data.volumes import load_cases, volume_map


def _shape(path):
    shape = volume_map(path).shape
    return shape[-3:]


def prepare_index(manifest, work_dir, source_intensity, *, training=False):
    cases = load_cases(manifest, require_reference=training)
    work_dir.mkdir(parents=True, exist_ok=False)
    index = work_dir / ("train.jsonl" if training else "infer.jsonl")
    with index.open("x", encoding="utf-8") as file:
        for case in cases:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", case.case_id):
                raise ValueError("Use case IDs containing only ASCII letters, digits, ., _, or -.")
            for dose, path in sorted(case.doses.items()):
                dims = _shape(path)
                if training and dims != _shape(case.reference):
                    raise ValueError(f"I3SB source/reference shape mismatch for {case.case_id}.")
                for z in range(dims[0]):
                    prefix = f"{case.case_id}_dose_{dose:g}".replace(".", "p")
                    name = f"{prefix}_z_{z:05d}.npy"
                    row = dict(case_id=case.case_id, dose=dose, name=name, slice_index=z,
                               input_volume=str(path.resolve()), volume_shape=list(dims),
                               source_intensity=source_intensity)
                    if training:
                        for side, volume in (("input", path), ("target", case.reference)):
                            array = _source_slice_to_model_range({**row, "input_volume": str(volume)})
                            dest = (work_dir / side / name).resolve()
                            dest.parent.mkdir(exist_ok=True)
                            with dest.open("xb") as stream:
                                np.save(stream, array, allow_pickle=False)
                            row[side] = str(dest)
                    file.write(json.dumps(row) + "\n")
    return index


def reconstruct(index, slices_dir, output_dir):
    groups = defaultdict(list)
    for row in _iter_index(index):
        groups[row["case_id"], float(row["dose"])].append(row)
    if not groups:
        raise ValueError("I3SB inference index is empty.")
    output_dir.mkdir(parents=True, exist_ok=False)
    for (case, dose), rows in groups.items():
        d, h, w = rows[0]["volume_shape"]
        rows = sorted(rows, key=lambda row: row["slice_index"])
        if [row["slice_index"] for row in rows] != list(range(d)):
            raise ValueError(f"Incomplete or duplicate slice index for {case}, dose {dose:g}.")
        volume = np.empty((d, h, w), dtype=np.float32)
        for z, row in enumerate(rows):
            y = np.load(slices_dir / row["name"], allow_pickle=False)
            if y.shape != (h, w) or not np.isfinite(y).all():
                raise ValueError(f"Invalid I3SB prediction shape or values: {row['name']}.")
            volume[z] = y
        name = f"{case}_dose_{dose:g}".replace(".", "p")
        if Path(name).name != name:
            raise ValueError("Invalid case ID in I3SB index.")
        with (output_dir / (name + ".npy")).open("xb") as stream:
            np.save(stream, volume, allow_pickle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--work-dir", type=Path, required=True)
    prepare.add_argument("--source-intensity", default="framework_normalized",
                         choices=("framework_normalized", "hu", "stored_offset"))
    prepare.add_argument("--train", action="store_true", help="Write paired normalized slices and a training index.")
    assemble = commands.add_parser("assemble")
    assemble.add_argument("--index", type=Path, required=True)
    assemble.add_argument("--slices-dir", type=Path, required=True)
    assemble.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare_index(args.manifest, args.work_dir, args.source_intensity, training=args.train))
    else:
        reconstruct(args.index, args.slices_dir, args.output_dir)


if __name__ == "__main__":
    main()
