# FFT prediction targets for the v1.1.0 expansion

These coefficients are derived prediction targets computed from existing native PHOEBE curves. The export contains no observations or new PHOEBE runs. It covers the train and development members of Cabbage's 2,000-curve quota batch. The [frozen feature schema](features.json) is byte-identical to the v1.0.0 comparison schema.

| Protected split | Native phases | Curves | Protected groups | File |
|---|---:|---:|---:|---|
| Train | 512 | 1,750 | 1,370 | [train-512.npz](train-512.npz) |
| Development | 512 | 125 | 97 | [development-512.npz](development-512.npz) |

[index.csv.gz](index.csv.gz) maps each original `curve_id` to its protected split and group, cohort file and zero-based row. The NPZ files contain all 512 native phase and normalized flux targets, the physical design vector, the group and stratum, and the mean plus 63 cosine and 63 sine coefficients. Development uses the kit role `validation`.

All 512 distinct native samples contribute. The archive grid starts at −0.5 cycles and has no repeated endpoint. The exporter rotates the curve to superior conjunction at phase zero, uses phase `j/512`, and divides by the median over the whole orbit. The archive's own normalization and its median in W/m² are also stored. For the unscaled negative-exponential DFT of normalized flux, the packed order is mean `Re(F[0])/512`, then `2 Re(F[k])/512` for k=1…63, then `−2 Im(F[k])/512` for k=1…63.

Each file carries the source release and a content revision. The source is [v1.1.0 at commit 3165c1c](https://github.com/paulnord/phoebe-native-corpus/tree/3165c1cd083bd50be4d1b68e70fbb62d4e73fb3b). Its release checksum manifest has SHA-256 `2e970238729e038aaaa5d6e63a6cbcf2e9aeef08dc2ea17a35a3fe9502744110`. The schema SHA-256 is `33c939931461c9ea7be16a542d651d0e56598d9ff740f0d08290dd1268af206f`. [Target checksums](SHA256SUMS)
