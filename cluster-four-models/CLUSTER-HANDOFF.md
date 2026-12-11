# Cluster handoff

This is an experiment kit, not a dataset update. The published v1.0.0 native corpus is the source; its phase and flux arrays and split assignments stay untouched.

## Boole: derive FFT training files

Start with the existing replay-ready train and development curves; add the coming batch only after its manifest and protected-group audit are complete. Read no sealed flux. Pin the corpus commit and the feature schema. Use every native phase on each curve, remove an explicitly identified repeated orbital endpoint in the derived copy only, rotate the uniform grid to start at phase zero, and normalize consistently. Never interpolate a coarse target to claim denser native resolution.

On development curves, benchmark exact Fourier reconstruction using 16, 32, 48 and 63 harmonics, and optionally 96/128 on a sufficiently dense cohort. Choose the common order before training or opening the sealed set. Write separate derived NPZ cohorts by split and original phase count with complete normalized flux as well as coefficients, IDs, group/stratum labels and the frozen feature-schema fingerprint. The circular model uses the flux; the other three use a Fourier output basis. Keep versions and checksums and do not add derived arrays or outputs to the public archive without permission.

The release sometimes stores numerically different fluxes at two coordinates one orbit apart. The v1.0.0 metadata explicitly distinguishes repeated orbital endpoints from phase samples. When flagged, drop the repeated endpoint before using prepare.py and record that choice; do not edit the raw row. Treat missing physical features, incorrect phase conventions and grid mismatches as blockers, not as zero-filled inputs.

Preserve the original memberships. For a stricter first comparison, quarantine whole protected train groups directly linked to development or sealed groups and development groups directly linked to sealed groups, using manifests/related-designs.csv.gz. Report the remaining hot-star support and any indirect neighborhood overlap; never promote sealed rows into training.

## Each assigned GPU: preflight, then one model

See [GPU-RUNBOOK.md](GPU-RUNBOOK.md). Start with `python gpu_train.py smoke --device cuda:0` in the authorized on-host PyTorch environment. Use available GPUs and never assume a host has an available compatible device. Report smoke outcomes and device mapping. If it passes and inputs are staged, run independent dense, wide, deep, and circular jobs on the same data, with one candidate per GPU. Compare validation only first. Report eclipse errors by geometry, time and resource use; freeze the selected model before sealed scoring. No checkout command starts compute.
