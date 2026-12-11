# PHOEBE Lab: four candidates, one GPU each

This bundle adds a conditional circular decoder and a common PyTorch runner.
It does not change PHOEBE Lab or launch any training jobs. The NumPy baselines
and data adapter in README.md are still included.

| Runner name | Model | What it predicts internally |
|---|---|---|
| dense | 3 dense layers, width 128 | Fourier coefficients |
| wide | Width 256, two 2-layer residual blocks | Fourier coefficients |
| deep | Width 128, eight 2-layer residual blocks | Fourier coefficients |
| circular | 3 × 256 dense encoder, then 32–512-phase circular decoder with channel widths 48/48/40/32/24 | Direct normalized flux at 512 fixed phases |

All models consume only a complete encoded physical settings vector. All
return 512 flux values from the runner. The Fourier networks evaluate their
coefficients on the same grid. The circular model predicts that grid directly,
with wraparound convolution, periodic phase channels, and slider conditioning
at each scale. It has approximately 636k weights, plus a small input-width
dependence. The wider and deeper Fourier variants have comparable weights
for a fixed feature count and harmonic order. Four GPU jobs are independent;
no distributed optimizer is required.

## Preflight

Use an already-working PyTorch environment on each host with compatible GPU
support. A CUDA-capable build is needed for NVIDIA; PyTorch exposes ROCm devices
via the cuda interface too. Confirm the visible GPU is free and authorized.
Stage the same bundle and input hashes everywhere. Do not use sealed data in
preflight. Run this locally on each assigned GPU:

```bash
python gpu_train.py smoke --device cuda:0
```

It tests all four forward/backward paths and compares the circular model's
initial forward predictions against the NumPy implementation. It fails if
PyTorch cannot see CUDA; it does not silently fall back to the CPU.
If sharing a host, assign disjoint devices via the site-approved scheduler or
CUDA_VISIBLE_DEVICES; with a single visible GPU use cuda:0. Save the output
and the reported GPU model/driver versions. Do not start a long run when the
smoke fails or on an occupied device.

## Inputs and comparable training

Freeze the grouped split, feature encoding, and harmonic order from exact
Fourier reconstruction on non-sealed data first. Use prepare.py (README.md)
to export one cohort per native grid count and partition. Use the same
eligible input files for all four candidates. The GPU runner accepts repeated
train/validation files, e.g. at 128, 256 and 512 distinct phases. Each native
grid must divide 512. The model predicts 512 values from settings alone;
a 128-phase native curve is compared at every fourth predicted phase, with
**all 128 available native points** used. No native targets are interpolated,
and no points from one curve cross a split. Evaluate on independent full
512-phase curves when judging resolution between coarse native samples.

All four use the same group-balanced sample probabilities and weighted
flux error plus phase-step loss on the native grid. Unlike the older
NumPy Fourier runner, the common GPU runner does not add a coefficient
penalty, so direct-flux versus Fourier is a more comparable experiment.
Validation reports are per phase-grid cohort and stratum. Before selecting,
also run the project’s native eclipse-presence, depth, width and timing checks
and browser latency measurements: this trainer alone is not a release gate.

Example for one assigned GPU; choose order on development data. Use the same
flags on the other GPUs, changing the architecture and output directory:

```bash
python gpu_train.py train --arch wide --device cuda:0 --harmonics 63 \
  --train train128.npz --train train256.npz \
  --validation validation128.npz --validation validation256.npz \
  --out runs/wide-seed42 --seed 42
```

Use validation, including metrics by geometry and eclipse regime, to select the
winner. Freeze a checkpoint by hash before evaluating it with the separate
score-sealed command. Preserve the corpus split and separately audit related
designs flagged across partitions. The runner rejects repeated curve or
protected-group IDs across different partitions, but upstream lineage rules
are still needed. Match the shape of the scored cohorts when comparing runs.

## Verification status

- NumPy circular decoder: tested full 512-phase output shape, numerical
  gradients, synthetic mixed-grid training, and sealed group-overlap rejection.
- PyTorch runner: Python syntax checked. PyTorch/CUDA were not installed in the
  authoring environment. Run the supplied GPU smoke before any actual training;
  no GPU training or GPU speed measurement is claimed yet.
