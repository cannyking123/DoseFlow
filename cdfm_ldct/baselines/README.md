# Comparison implementations

Six local comparison implementations are retained in `native_models.py`.
FoundDiff and I³SB use the local CT adapters in this directory with
user-supplied upstream source and weights; neither upstream repository is
vendored. No images, predictions, pretrained weights, or split lists are included.

| CLI name | Implementation |
| --- | --- |
| `red_cnn` | Slice-wise RED-CNN with the 3D volume interface |
| `pdf_style_red_cnn` | Local RED-CNN with dose-only feature modulation; not the original geometry-dependent PDF framework |
| `restormer` | [Restormer](https://github.com/swz30/Restormer) with a CT slice interface |
| `amir` | [AMIR](https://github.com/Yaziwel/All-In-One-Medical-Image-Restoration-via-Task-Adaptive-Routing) with a CT slice interface |
| `rddm` | [RDDM](https://github.com/nachifur/RDDM) with the local 3D residual/noise predictor, 10 inference steps |
| `corediff` | [CoreDiff](https://github.com/qgao21/CoreDiff) with adjacent-slice context, 10 inference steps |

`native.py` exposes `build_baseline()`, `baseline_loss()`,
`load_baseline_weights()` and `restore_baseline()`. To restore an aligned
NumPy volume and optionally score it against the paired reference:

```sh
python -m cdfm_ldct.baselines --method pdf_style_red_cnn --checkpoint /path/to/weights.pt \
  --source ldct.npy --reference ndct.npy --dose 0.10 --region chest --output restored.npy
```

Inputs use the DoseFlow conventions. Use `--scale hu` for HU input. Saved
predictions are normalized arrays. These models run their own denoiser or
diffusion sampler, not the DoseFlow solver. Restormer and AMIR use the
32-channel entry width of the archived weights (the legacy configuration's
`base_channels` alias superseded `dim`). Some archived checkpoints contain
legacy serialized metadata; use the optional `--trusted-checkpoint` switch
only with your own trusted weights.

## FoundDiff

Install the [FoundDiff upstream](https://github.com/hao1635/FoundDiff) dependencies
and use the source layout of commit `c85a3a0e87ae2e4587650f0fb7efc15f3311d8e2`.
Provide the original FoundDiff restoration EMA, the original DA-CLIP
checkpoint, and local RN50 weights. The adapter uses the upstream
two-step sampler and restores a volume without using a reference image:

```sh
python -m cdfm_ldct.baselines.founddiff --upstream /path/to/FoundDiff \
  --checkpoint /path/to/model-400.pt --dose-clip /path/to/DA-CLIP.pth \
  --clip-weights /path/to/RN50.pt --source ldct.npy --output restored.npy \
  --trusted-checkpoint
```

Use trusted sources and weights only; both the upstream code and its legacy
weights execute locally. This runner provides CT inference, not the upstream
training script. Use the upstream setup for its compiled sampler dependency.

## I³SB

Use a user-supplied [I³SB checkout](https://github.com/wangya22/I3SB) at commit
`892c0405f4b519cadf3c74abc71e81b7ea11c43a` with its dependencies. The runner
imports its guided-diffusion network and Schrödinger bridge posterior without
replacing them. Use the archived CT checkpoint layout (`net`, `ema`, `config`).
Example on Linux for the 25-step keyed sampler:

```sh
python -m cdfm_ldct.baselines.i3sb_volumes prepare --manifest test.jsonl --work-dir work_i3sb
python -m cdfm_ldct.baselines.i3sb infer --external-root /path/to/I3SB \
  --index work_i3sb/infer.jsonl --checkpoint /path/to/latest.pt --output-dir i3sb_slices \
  --nfe 25 --eta 0 --clip-denoise --keyed-sampling --stream-index --batch-size 8 --amp
python -m cdfm_ldct.baselines.i3sb_volumes assemble --index work_i3sb/infer.jsonl \
  --slices-dir i3sb_slices --output-dir i3sb_volumes
```

For custom training, prepare paired slices using `prepare --train` and pass
the generated training index to `python -m cdfm_ldct.baselines.i3sb train`.
See each command's `--help` for runtime options. Device, precision, and
parallel scheduling can affect numerical equality with the historical run.

Check applicable upstream terms before redistributing derived code or weights.
The Restormer copyright and license notice is included in
[`LICENSE.Restormer.txt`](LICENSE.Restormer.txt).
