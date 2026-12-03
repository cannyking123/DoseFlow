# DoseFlow

## Overview

DoseFlow restores low-dose CT by integrating a shared conditional velocity field from the source-dose coordinate to the normal-dose reference coordinate.

- **DoseFlow-S** takes one low-dose CT volume, its relative dose, and the anatomical region.
- **DoseFlow-M** uses those inputs plus auxiliary low-dose CT observations of the **same case**, spatially aligned with the source.

The repository does not include model weights, CT data, or predictions.

![DoseFlow overview showing dose-dependent flow start coordinates and the DoseFlow-M auxiliary CT encoder.](docs/overview.svg)

## Installation

Use Python 3.10 or later with PyTorch 2.1 or later. Install the PyTorch build appropriate for your hardware before training on CUDA. From the repository root:

```bash
python -m pip install -e .
```

For the optional CT preparation tools, use `python -m pip install -e '.[preprocessing]'`. The synthetic tests run on CPU and were checked with Python 3.10, PyTorch 2.1.0, and NumPy 1.24.4. The preprocessing tests require the optional dependencies.

```bash
python -m unittest discover -s tests -v
```

## Data format

Use single-channel NumPy volumes in `[D, H, W]` or `[1, D, H, W]` order. With raw HU inputs, pass `--scale hu` to clip to −1000 to 2000 HU and map that range to [−1, 1]. For inputs already normalized to [−1, 1], use the default `--scale normalized`.

Create `train.jsonl` and `val.jsonl` with one JSON object per case. Paths are relative to the manifest file.

```json
{"case_id":"example","region":"chest","reference":"ct/example_ndct.npy","doses":{"0.10":"ct/example_d10.npy","0.17":"ct/example_d17.npy","0.25":"ct/example_d25.npy","0.50":"ct/example_d50.npy"}}
```

Use `chest` or `abdomen` and express the dose as a fraction of normal dose. Training and validation require aligned volumes at all four example dose levels and a paired normal-dose target. Keep cases disjoint across training, validation, and testing. Verify physical alignment before exporting to NumPy, which does not store a spatial affine.

See [CT preprocessing](preprocessing/README.md) for NIfTI conversion and optional projection-based simulation.

## Quick start

Train either variant with its default recipe:

```bash
doseflow train --variant s --train-manifest train.jsonl --val-manifest val.jsonl --output-dir runs/s
doseflow train --variant m --train-manifest train.jsonl --val-manifest val.jsonl --output-dir runs/m
```

Restore a volume using a checkpoint produced by training.

```bash
doseflow infer --variant s --checkpoint runs/s/best.pt --source ct/input.npy --region chest --dose 0.10 --output restored_s.npy

doseflow infer --variant m --checkpoint runs/m/best.pt --source ct/input.npy --region chest --dose 0.10 \
  --aux 0.17 ct/d17.npy --aux 0.25 ct/d25.npy --aux 0.50 ct/d50.npy --output restored_m.npy
```

For DoseFlow-M, the released CLI excludes the source dose and source file from the supplied 10%, 17%, 25%, and 50% dose bank and selects the three highest eligible doses. It requires three distinct, spatially aligned auxiliary CTs from the same case and raises an error if fewer than three are eligible. The paper evaluates other auxiliary counts in a separate ablation.

The commands assume normalized input. Add `--scale hu` for raw HU volumes and `--output-scale hu` if you want to save the prediction in HU.

## Training, evaluation & baselines

- [Training and evaluation protocols](docs/reproduction.md) describes the Mayo checkpoint mapping, training schedules, and benchmark usage.
- [Baseline implementations and adapters](cdfm_ldct/baselines/README.md) documents the eight comparison methods.
