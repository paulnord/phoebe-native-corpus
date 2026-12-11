# FFT prediction targets for the v1.2.0 sampling batch

These files contain prediction targets derived from existing native PHOEBE light curves. No observations or new simulation runs are included. The source is the [tagged v1.2.0 batch](https://github.com/paulnord/phoebe-native-corpus/tree/025ceb9ba5ae3dd75df7f15bdc7f09eaa7f976f7/batches/v1.2.0-batch) at commit `025ceb9ba5ae3dd75df7f15bdc7f09eaa7f976f7`. Its SHA-256 release-manifest fingerprint is `67c72e5b0573b08901cb06fc584dfacb1fae765dd8e6e1c6869c5264fcc72d80`.

| Protected split | Distinct native phases | Curves | Protected groups | File |
|---|---:|---:|---:|---|
| Train | 512 | 2,042 | 1,621 | [train-512.npz](train-512.npz) |
| Development | 512 | 460 | 385 | [development-512.npz](development-512.npz) |

[index.csv.gz](index.csv.gz) maps each original curve ID to its file, zero-based row, group and protected split. Development uses the kit role `validation`. Each NPZ includes the 103 physical inputs, full normalized flux target, shared phase grid, 127 Fourier coefficients and source conventions. [Feature schema](features.json) · [Checksums](SHA256SUMS)

All 512 native samples contribute. The archived grid spans one orbit starting at −0.5 cycles, with no repeated endpoint. Flux is rotated to superior conjunction at phase zero and divided by its whole-curve median. For the unscaled negative-exponential DFT of that normalized target on phase j/512, the columns are Re(F[0])/512, 2 Re(F[1…63])/512, then −2 Im(F[1…63])/512.
