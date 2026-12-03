# Reproducing the DoseFlow experiments

Prepare the case-disjoint manifests described in the [main README](../README.md). The study used a 256 × 256 in-plane grid and retained through-plane sampling. The [preprocessing guide](../preprocessing/README.md) describes the optional CT preparation tools.

## Experiment and checkpoint mapping

| Experiment | Training recipe | Checkpoint used in the paper |
| --- | --- | --- |
| Mayo main eight doses and final reference for the DoseFlow-S component ablation | DoseFlow-S trained from scratch | Best EMA at iteration 50,000 |
| Mayo main eight and additional 20 doses using the highest-three auxiliary-dose policy | DoseFlow-M trained from scratch | Best EMA at iteration 40,000 from a 50,000-iteration training run |

## Training recipes

Use the commands in [Quick start](../README.md#quick-start) for the scratch runs. The default settings are a 48 × 64 × 64 patch, AdamW, 50,000 attempted optimizer iterations, a microbatch size of **1**, **4** gradient accumulation steps, seed 42, EMA momentum 0.999, and mixed precision on CUDA. The batch settings are `--batch-size 1 --accumulate 4` in the [training CLI](../cdfm_ldct/cli.py). Scratch training uses a 1,000-iteration warmup to a learning rate of `1e-4` followed by cosine decay to `2e-5`.

The objective sums the unweighted flow-matching MSE and the L1 reconstruction error at the four-step Heun endpoint. DoseFlow-M trains with the full four-dose observation bank.

Full-volume validation selects the best EMA by mean PSNR. Validation uses 12 Heun steps for DoseFlow-S and four for DoseFlow-M, with the full four-dose bank for DoseFlow-M. Both variants use four Heun steps for held-out inference. A run without a validation manifest saves the final EMA as `last.pt`. The paper's full training and evaluation runs were not repeated for this release.

## Inference and scoring

```bash
doseflow benchmark --variant s --checkpoint runs/s/best.pt --manifest test.jsonl --dose-set main8 --output-dir scores/main8_s
doseflow benchmark --variant m --checkpoint runs/m/best.pt --manifest test.jsonl --dose-set all28 --output-dir scores/all28_m
```

Use `--dose-set manifest` for an external evaluation manifest to score the doses listed for each case.

- Inference uses sliding windows with 25% overlap and uniform averaging. The predictions are not clipped after inference.
- For the DoseFlow-M benchmark, select the three highest remaining doses from 10%, 17%, 25%, and 50% after excluding the source dose and source image. Pass the selected images in ascending dose order. A 50% source uses 10%, 17%, and 25%. Each of the additional 20 doses uses 17%, 25%, and 50%. The normal-dose reference is used for scoring.
- PSNR and axial-slice SSIM use a data range of 1 after mapping intensities from the normalized [−1, 1] convention to the [0, 1] convention. Predictions are scored without clipping. SSIM uses an 11 × 11 Gaussian window with σ = 1.5 and reflection padding, with equal weight for each axial slice.
- MAE and RMSE are reported in HU. The benchmark writes per-case and per-dose scores to `per_case_dose.csv` and means grouped by anatomical region and dose to `mean_by_region_dose.csv`.
