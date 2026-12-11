# Fourier reconstruction on the non-sealed pilot

All 201 successful non-sealed pilot curves are included. 200 belong to complete quota groups. Each curve uses its original 512 distinct samples and the median-normalized native flux. The orders were fixed in the sampling plan. All stored spectra retain the DC term and the full range to the Nyquist bin.

| Harmonics | Pooled RMS | Worst sample | Primary missed / invented | Secondary missed / invented |
|---:|---:|---:|---:|---:|
| 16 | 0.0028363 | 0.0803385 | 0 / 42 | 0 / 37 |
| 32 | 0.0006391 | 0.0366250 | 0 / 29 | 0 / 27 |
| 48 | 0.0002848 | 0.0139153 | 0 / 2 | 0 / 7 |
| 63 | 0.0001508 | 0.0061245 | 0 / 1 | 0 / 1 |
| 96 | 0.0000769 | 0.0030015 | 0 / 0 | 0 / 0 |
| 128 | 0.0000524 | 0.0017080 | 0 / 0 | 0 / 0 |

RMS is pooled over equally weighted curves and samples. Worst sample is the largest absolute relative-flux error in the full non-sealed pilot. An order of 16 keeps bins 0 through 16. The series origin is stored phase −0.5.

| Harmonics | Primary depth error | Secondary depth error | Primary width error | Secondary width error | Primary timing error | Secondary timing error |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0.015168 | 0.003720 | 0.026396 | 0.024127 | 0.008496 | 0.020312 |
| 32 | 0.004579 | 0.001549 | 0.009652 | 0.008676 | 0.005859 | 0.005859 |
| 48 | 0.001957 | 0.000772 | 0.004286 | 0.004225 | 0.006543 | 0.009766 |
| 63 | 0.001116 | 0.000458 | 0.002137 | 0.002207 | 0.004590 | 0.007422 |
| 96 | 0.000442 | 0.000203 | 0.000568 | 0.000603 | 0.003906 | 0.003906 |
| 128 | 0.000251 | 0.000172 | 0.000326 | 0.000371 | 0.003906 | 0.003906 |

The second table reports 95th-percentile absolute errors. Depth is measured in median-normalized flux. Width is full width at half depth in cycles. Timing is the phase of maximum eclipse deficit. Width and timing errors compare events detected in both curves and timing uses the shortest circular phase difference. Detection requires at least two adjacent samples with deficit ≥0.0001.

The native reference had 134 detectable primary events and 133 detectable secondary events. The median detected depths were 0.13643 and 0.07913, with median widths of 0.09365 and 0.09163 cycles.

Detached and semi-detached deficits use a second native only-horizon calculation with the same phases and normalization. Contact systems use the two photometric minima relative to a periodic baseline through the native quadrature maxima. Primary and secondary windows are identified by conjunction, so either eclipse can be deeper. At 512 samples, un-interpolated minimum timing has a resolution of 1/512 cycle. Per-curve records include native and reconstructed depths, widths, timings and detection flags. [Per-curve morphology](pilot-morphology-all-native.jsonl.gz) · [Full numerical statistics](pilot-fft-all-native.json)

![Worst-sample and pooled RMS Fourier reconstruction errors versus harmonic order on the non-sealed pilot.](pilot-convergence.png)
