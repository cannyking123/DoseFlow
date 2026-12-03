# CT preprocessing

Run the commands from the repository root after installing the optional dependencies described in the [main README](../README.md#installation). For already aligned NumPy volumes, go directly to the [data format](../README.md#data-format) and manifest instructions.

## Extract projection inputs

`extract_projection.py` reads a CT projection series and prepares the projection metadata and photon-statistics inputs used by the simulator.

```bash
python preprocessing/extract_projection.py --projection-dir /path/to/projection_series --output-dir prepared/chest_case_001
```

## Simulate additional dose levels

`simulate_ldct.py` implements the projection-informed, residual-calibrated V2.2 simulator. Use authorized, aligned low-dose and normal-dose NIfTI pairs for residual and noise power spectrum calibration. For the projection-informed branch, provide the case directory with projection metadata and the corresponding photon-statistics arrays. The example uses an existing 10% low-dose chest CT as the reference.

```bash
python preprocessing/simulate_ldct.py --full-nii /path/to/ndct.nii.gz --low-nii /path/to/chest_ldct_10pct.nii.gz \
  --case-dir prepared/chest_case_001 --output-dir simulated/chest_case_001 --reference-dose 0.10 --dose 1.0 0.10 0.17 0.25 0.50
```

`--reference-dose 0.10` gives the actual dose fraction of the existing low-dose CT passed through `--low-nii`. `--dose` lists the output dose fractions to simulate. Including `1.0` exports the normal-dose reference. Inspect each case report to see whether the projection-informed branch ran. Missing projection inputs can trigger residual-only scaling.

## Calibrate by anatomical region

For cohort runs, use `--full-dir`, `--low-dir`, `--case-root-dir`, and `--batch-output-root`. Supply `--calibration-case-ids` with one paired calibration case ID per line so that calibration and holdout cases remain distinct. For the second pass, provide the anatomy-specific gains produced by your calibration workflow using `--body-part-gain-json`. Cohort-specific gains should be estimated from the paired data and acquisition protocol being reproduced.

## Export aligned NumPy volumes

```bash
python preprocessing/prepare_volume.py --input /path/to/ldct.nii.gz \
  --reference-grid /path/to/ndct.nii.gz --output ct/input.npy
```

Verify physical alignment of all observations and the reference before losing spatial metadata on NumPy export. The study used a 256 × 256 in-plane grid and retained through-plane sampling. External data may need a different resampling grid. Use `--keep-grid` for volumes already on the intended grid.
