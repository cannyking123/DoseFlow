# DoseFlow

Code accompanying the DoseFlow manuscript. DoseFlow-S restores one low-dose CT
volume. DoseFlow-M additionally uses spatially aligned low-dose observations of
the same case. Both predict a conditional velocity field and restore the input
by integrating from its log-dose coordinate to the full-dose coordinate.

This package contains the model definitions, training and inference code, dose
benchmark scoring, baseline implementations, and optional data preparation code. It contains no patient
data, split lists, calibration files, weights, predictions, or experiment logs.
See [the baseline instructions](cdfm_ldct/baselines/README.md) for the local
comparison implementations and external adapters. No third-party repository
or segmentation model is bundled. Preparing the
input data and obtaining or training the corresponding checkpoints are required
to reproduce the numerical results. This is research code.

## Install

From this directory, using a Python 3.10+ environment with PyTorch (install the
CUDA build suitable for the local hardware for training):

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

For the optional NIfTI, CT projection and simulation tools, install
`python -m pip install -e '.[preprocessing]'`. The tests above use synthetic
inputs on CPU. Preprocessing tests are skipped unless the optional dependencies
are installed.

## Inputs

Use aligned single-channel NumPy volumes in `[D,H,W]` (axial slice, row,
column) or `[1,D,H,W]` order. For the study, the in-plane grid is 256 × 256;
the through-plane sampling is retained. For raw HU volumes use `--scale hu`
to clip to [−1000, 2000] HU and scale to [−1, 1]. For already normalized
volumes use the default, `--scale normalized`. Do not normalize twice.
Shape equality is checked, but physical alignment must be verified before
exporting to NumPy, which does not carry a spatial affine.

Each train, validation, or benchmark manifest is JSON Lines: one record per
case, with paths resolved relative to the manifest. Example only:

```json
{"case_id":"example","region":"chest","reference":"ct/example_ndct.npy","doses":{"0.10":"ct/example_d10.npy","0.17":"ct/example_d17.npy","0.25":"ct/example_d25.npy","0.50":"ct/example_d50.npy"}}
```

Use `chest` or `abdomen`; write dose as a fraction of normal dose, not a
percentage. Training and validation require all four training doses and
the paired NDCT. Keep subjects disjoint across train, validation and test.

## Train

```bash
doseflow train --variant s --train-manifest train.jsonl --val-manifest val.jsonl --output-dir runs/s
doseflow train --variant m --train-manifest train.jsonl --val-manifest val.jsonl --output-dir runs/m
```

The default recipe starts from random initialization. It uses 48 × 64 × 64
patches, AdamW, 50,000 attempted iterations, one patch per microbatch, four
gradient accumulation steps, seed 42, EMA 0.999, and CUDA mixed precision.
The learning rate warms up to 1e−4 over 1,000 iterations and decays to 2e−5
with a cosine schedule. The objective is unweighted flow-matching MSE plus
the L1 reconstruction error at the four-step Heun endpoint. DoseFlow-M
trains with the full four-dose bank. Full-volume validation selects the EMA
checkpoint by mean PSNR; S uses Heun-12 at validation, and M uses Heun-4 with
the full bank. Both use Heun-4 for held-out inference. Training without a
validation manifest saves the final EMA but does not select a best checkpoint.

The archived additional-dose and external **denoising** runs use the
pretrained-initialization DoseFlow-S. To train that recipe, first train the
initializer, then initialize the enhanced network with its EMA:

```bash
doseflow train --variant s --recipe pretrain --train-manifest train.jsonl --val-manifest val.jsonl --output-dir runs/s_backbone
doseflow train --variant s --recipe finetune --init-backbone runs/s_backbone/best.pt --train-manifest train.jsonl --val-manifest val.jsonl --output-dir runs/s_finetune
```

Fine-tuning freezes the initialized backbone for the first 500 iterations,
uses a base learning rate of 2e−5 (500-step warmup, cosine decay to 2e−6), and
applies a 2× learning-rate multiplier to the added modules. The standalone
entry point preserves the model and active objective; it does not replay the
original job scheduling, resume state, or GPU execution environment, and is
not a bitwise training reproduction.

## Infer and evaluate

```bash
doseflow infer --variant s --checkpoint runs/s/best.pt --source ct/input.npy --region chest --dose 0.10 --output restored_s.npy

doseflow infer --variant m --checkpoint runs/m/best.pt --source ct/input.npy --region chest --dose 0.10 \
  --aux 0.17 ct/d17.npy --aux 0.25 ct/d25.npy --aux 0.50 ct/d50.npy --output restored_m.npy

doseflow benchmark --variant s --checkpoint runs/s/best.pt --manifest test.jsonl --dose-set main8 --output-dir scores/main8_s
doseflow benchmark --variant s --checkpoint runs/s_finetune/best.pt --manifest test.jsonl --dose-set extra20 --output-dir scores/extra20_s
doseflow benchmark --variant m --checkpoint runs/m/best.pt --manifest test.jsonl --dose-set all28 --output-dir scores/all28_m
```

Inference uses 25% sliding-window overlap and uniform averaging. The output
is normalized unless `--output-scale hu` is supplied; no post-inference
intensity clipping is applied. The M benchmark selects three images from the
10%, 17%, 25%, and 50% bank: exclude the source, take the three highest
remaining doses, and pass them in ascending dose order. For a 50% source the
auxiliary doses are 10%, 17%, and 25%; for each of the additional 20 unseen
doses they are 17%, 25%, and 50%. The standard-dose target is never an
inference input. For single-input restoration use S.

The benchmark writes per-case/per-dose PSNR, axial-slice SSIM, MAE (HU) and
RMSE (HU), and region-by-dose means. PSNR and SSIM use the [0, 1] evaluation
scale; SSIM uses an 11 × 11 Gaussian window with σ = 1.5 and reflection
padding on axial slices. Use `--dose-set manifest` to score only the doses
listed in an external evaluation manifest.

The manuscript experiment-to-checkpoint mapping is:

| Experiment | Archive preset |
| --- | --- |
| Mayo main eight doses, final S component reference | S scratch, best EMA at iteration 50,000 |
| Mayo additional 20 doses and AirRC/CT-ORG external denoising | S pretrained initialization, best EMA at iteration 50,000 |
| Mayo M main eight and additional 20 with the highest-three test policy | M scratch, best EMA at iteration 40,000; 50,000 training budget |

Checkpoint loading accepts a plain EMA state dict or a dictionary containing
`ema_model`, with a strict model-key check. For a legacy, trusted project
checkpoint that also stores configuration and RNG objects, the loader can be
explicitly switched with `--trusted-checkpoint`; never use that switch on
an untrusted file.

## Optional CT preparation

```bash
python preprocessing/extract_projection.py --projection-dir /path/to/projection_series --output-dir prepared/case_001
python preprocessing/simulate_ldct.py --full-nii /path/to/ndct.nii.gz --low-nii /path/to/official_ldct.nii.gz \
  --case-dir prepared/case_001 --output-dir simulated/case_001 --dose 1.0 0.10 0.17 0.25 0.50
python preprocessing/prepare_volume.py --input /path/to/ldct.nii.gz \
  --reference-grid /path/to/ndct.nii.gz --output ct/input.npy
```

`simulate_ldct.py` is the archived projection-informed, residual-calibrated
V2.2 simulator, with machine-specific paths removed. Use the authorized
official LDCT/NDCT pairs for residual and NPS calibration, and supply
projection metadata and the corresponding photon-statistics arrays for the
projection-informed branch. Set `--reference-dose` explicitly if it cannot be
inferred from the case metadata or identifier. `--output-dir` applies to
single-case runs. For cohort preparation, use the batch flags and
an explicit `--calibration-case-ids` file; for the second pass supply the
appropriate `--body-part-gain-json` from the calibration workflow. None of
these inputs are distributed here. Inspect the simulator's per-case reports:
missing projection inputs can trigger its residual-only fallback. The example
is a usage example, not a replacement for the study's paired-data preparation
protocol or its cohort-specific calibration. External data may require a
different pre-resampling grid; do not apply another resize to already aligned
256 × 256 volumes.

## Software and packaging

The velocity networks and their state-dict keys, dose coordinates, Heun update
and metric kernels are retained from the model archive. A compact runner and
path-independent data interface replace the internal experiment launcher.
The CPU checks used Python 3.10, PyTorch 2.1.0, and NumPy 1.24.4;
the full paper training and evaluation runs were not repeated for this package.
