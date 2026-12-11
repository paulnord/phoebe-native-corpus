# PHOEBE Lab: Fourier preview candidates

Two runnable NumPy CPU prototypes. Both receive the same global physical features and predict all Fourier coefficients in one pass. Neither is enabled in PHOEBE Lab. No native curves have been used to train these prototypes.

| Candidate | Architecture | Role |
|---|---|---|
| `dense` | Three 128-wide ReLU hidden layers | Compact reference |
| `residual` | 256-wide stem, two two-layer 256-wide residual blocks | Higher capacity for interacting parameters |

Width is configurable. The head is linear, with one mean flux and one cosine/sine pair for each harmonic. The trainer uses Adam, train-only scaling and centering, and identical objectives: native-flux error (with extra weight at steep changes), adjacent-phase flux difference, and coefficient error. Negative predictions are not hidden; they are counted. No architecture or harmonic count is a release recommendation yet.

## Run the synthetic test

Python 3.11+ and NumPy. Run from this directory:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python smoke_test.py
```

The test verifies coefficient sign and reconstruction, numerical gradients, grouped sampling weights, synthetic fit for each architecture, frozen scoring, and rejection of leaked split IDs. See `SMOKE-RESULTS.txt`. It does not test actual eclipses, browser latency, or GPU performance.

## Prepare an audited cohort from the corpus

The actual corpus export was not available when this package was built. One thin mapping from its final schema to the interface below is still required. Do not infer missing physics. Keep the unmodified corpus and manifest; this is an experiment export, not the archival format.

1. Export one JSONL (or JSONL.gz) file per frozen partition. Use lowercase `train`, `validation`, and `sealed`. Never feed a sealed file to the trainer. Related geometries, paired atmosphere runs, and slider sweeps need the **same canonical group ID** even when their source IDs differ. Reject crossing groups upstream as well as with the trainer's checks. Do not put IDs, source names, split labels, PHOEBE outcomes, or derived eclipse labels into the predictor.
2. Freeze a single feature specification. At minimum put an ordered `feature_names` list and a `phase_zero` string in `features.json`. Also record units, transforms, category mappings, applicability encodings, provenance and the precise feature-build rules in that same file. Include fixed settings. Recommended encodings: geometry, donor, component atmosphere and passband as indicators; log positive scale variables (period, mass ratio and temperatures) where useful; `cos(i)`, `e*cos(omega)`, `e*sin(omega)`; physical fractional radii and applicable Roche constraints. Record fixed physics options that affect flux, and use explicit applicability flags for inapplicable fields. Unknown settings stay out. Fit any data-driven encoding to training only. The trainer preserves the feature file hash.
3. Each row must contain `curve_id`, `group_id`, `stratum`, `partition`, `fft_ready`, `replay_ready`, `training_allowed`, `phase_zero`, `features` (name→number), `phase` and `flux`. Use sufficiently supported strata such as geometry × atmosphere × eclipse regime. Document rare or singleton cells rather than silently making each one equally important. The default training sampler weights each present stratum equally, each group within it equally, and each row within that group equally. A group represented in multiple strata receives weight in each; keep that in mind when defining strata. All related rows still belong to a single partition.
4. Pick a dense uniform cohort for the first comparison. Each split file uses one native phase count; counts can differ between split files. The adapter rotates to phase zero, drops a consistent duplicate endpoint, normalizes by median flux, and refuses irregular, incomplete, or non-phase-zero-sampled cycles. It never interpolates. Fourier modes must be below Nyquist. Compare exact FFT reconstruction across candidate orders on development data before setting the model output size. A coarse grid does not establish accuracy between its points.

Example (after the corpus/schema audit; not a command that runs immediately on the provisional inventory):

```bash
K=64  # illustrative; choose from exact reconstruction on validation
python prepare.py train.jsonl.gz features.json train.npz --role train --harmonics "$K"
python prepare.py validation.jsonl.gz features.json validation.npz --role validation --harmonics "$K"
python train.py train --train train.npz --validation validation.npz --arch dense --out run-dense
python train.py train --train train.npz --validation validation.npz --arch residual --out run-residual
```

The adapter creates NPZ with `x`, `coef`, native `flux`, `phase`, feature names/fingerprint, IDs, groups, strata, eligibility and split role. If Cabbage already exports FFT targets to this interface, use them directly: the reader verifies their convention against native flux. For harmonic order K, the target is `[mean, cos1…cosK, sin1…sinK]`; coefficient pairs are `2 Re(FFT[k])/N`, `-2 Im(FFT[k])/N`. Phase is `j/N` and no duplicate endpoint is included.

## Select, freeze, then score

- Compare identical splits, phase conventions, losses, and seeds; try a second seed if the result is close. Each run writes `validation.json` and the best validation checkpoint. It reports exact-FFT error separately from achieved model error, including per-stratum RMS, maximum point error, orbital-minimum error and adjacent-phase error.
- Those are diagnostics, not a release gate. Before choosing a candidate, run the existing native-matched primary/secondary timing, width, depth, missed/invented eclipse checks on validation, plus browser timing and coverage checks. The orbital-minimum metric is **not** an independent test of both eclipses. Compare on the same accepted cases as the incumbent; verify native refusals separately.
- Record the chosen model and feature/data fingerprints before opening sealed scores. The CLI guards against ID overlap and accidental role mixing; it is not a substitute for holding the data physically separate and avoiding repeated sealed evaluation.

```bash
python prepare.py final.jsonl.gz features.json final.npz --role sealed --harmonics "$K"
python train.py score-sealed --weights run-CHOSEN/weights.npz --sealed final.npz --out sealed-once.json
```

No branch, production release, large simulation batch or cluster launch is part of this package.
