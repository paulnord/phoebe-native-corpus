# Native PHOEBE corpus v1.1.0

The primary corpus contains **52,638 unique Johnson V light curves**. The expansion filled all **2,000** requested slots. Its curves span 1,904 physical configurations, 1,564 protected groups and 1,250 held-together neighborhoods. A different inclination counts as a new configuration. Blackbody and TMAP runs of the same binary count as two curves from one configuration. The full index also preserves 22 successful blackbody curves whose TMAP partners were refused. Those supplementary groups contain 21 training-partition curves and one sealed curve, bringing the total stored to **52,660**. [Combined index](manifests/curves.csv.gz) · [Protected groups](manifests/groups.csv.gz) · [Sources](manifests/sources.json)

| Primary corpus | Train | Development | Diagnostic | Sealed | Total |
|---|---:|---:|---:|---:|---:|
| v1.0.0 archive | 35,040 | 5,460 | 700 | 9,438 | 50,638 |
| New native curves | 1,750 | 125 | 0 | 125 | 2,000 |
| **v1.1.0 primary** | **36,790** | **5,585** | **700** | **9,563** | **52,638** |
| Replay- and FFT-ready primary | 35,556 | 5,281 | 620 | 9,093 | 50,550 |

## New coverage

| Region | Primary atmosphere | Train | Development | Sealed |
|---|---|---:|---:|---:|
| Broad ordinary detached | CK2004 | 160 | 12 | 12 |
| Broad contact | CK2004 | 160 | 9 | 9 |
| Broad semi-detached, primary donor | CK2004 | 160 | 8 | 8 |
| Broad semi-detached, secondary donor | CK2004 | 160 | 8 | 8 |
| Broad hot detached | Blackbody | 80 | 8 | 8 |
| Broad hot detached | TMAP (`tmap_sdO`) | 80 | 8 | 8 |
| Small-radius grazing detached | CK2004 | 450 | 30 | 30 |
| Shallow contact | CK2004 | 200 | 14 | 14 |
| Near-lobe semi-detached, primary donor | CK2004 | 100 | 8 | 8 |
| Near-lobe semi-detached, secondary donor | CK2004 | 100 | 8 | 8 |
| Detached temperature bridge | CK2004 | 100 | 12 | 12 |

All new secondaries use CK2004. The four broad ordinary training strata span primary temperatures of 3,561–24,861 K, primary masses of 0.423–11.895 solar masses, and periods of 0.200–94.565 days. The paired hot primaries span 45,455–138,805 K. Each bridge temperature bin contributed 25 dedicated curves and three more in each holdout. The bridge training targets span 25,004–43,578 K, reaching 43,968 K across all partitions. Of 1,488 candidate designs screened in both the Johnson V and bolometric tables, 650 passed at both components' temperature, mean gravity and composition. The other 838 failed the support probe before native light-curve generation. [Region, geometry, atmosphere, passband and split](expansion/reports/coverage.csv) · [Temperature extrema](expansion/reports/temperature.csv) · [Bridge probes](expansion/plan/bridge-table-probes.jsonl.gz)

The 150 grazing training designs each have three inclinations and span `(R1+R2)/a` from 0.09118 to 0.20926. In all 150 triplets the inside curve had two detectable eclipses. None of the near or outside curves reached the frozen threshold of a relative-flux deficit of 0.0001 on two adjacent phases. The 200 shallow-contact training successes span fill-out 0.0202–0.0998. Their smallest mass ratio was 0.2257. All 23 attempted designs below that mass ratio across the three partitions were refused by the native mesh. The near-lobe training successes span 0.8553–0.9935 of the non-donor's Roche lobe. [Grazing measurements](expansion/reports/grazing-counts.csv) · [Native refusals by reason and stratum](expansion/reports/refusals.csv)

## Native generation and replay

The four hosts completed 3,289 native light-curve attempts in a 14.0-minute window. There were 2,022 successful outputs, 1,062 atmosphere-coverage refusals and 205 mesh refusals. Each stratum filled within its frozen attempt limit. Throughput below counts quota curves over each host's first lease to last receipt, including idle time between them. The maximum worker RSS is in MiB. [Quota accounting](expansion/reports/quotas.csv) · [Host timing and memory](expansion/reports/hosts.json) · [Pilot host measurements](expansion/reports/pilot-hosts.json)

| Host | Quota curves | Attempts | Native refusals | Wall minutes | Quota curves/min | Peak worker RSS |
|---|---:|---:|---:|---:|---:|---:|
| Cabbage | 501 | 828 | 324 | 12.41 | 40.36 | 252.0 |
| Ada | 549 | 909 | 353 | 13.16 | 41.71 | 249.7 |
| Boole | 533 | 854 | 316 | 13.99 | 38.10 | 256.9 |
| Somerville | 417 | 698 | 274 | 8.04 | 51.89 | 257.0 |

Somerville's initial reference differed by 0.0006163 in normalized flux. Forcing OpenBLAS to use its Haswell kernel reduced that to 2.22 × 10⁻¹⁶. Matching NumPy's CPU dispatch as well gave bit-identical raw and normalized reference curves on all four hosts. Ada independently replayed seven new training curves originally computed on Boole or Cabbage, covering all three geometries, both donors, the temperature bridge and both hot atmospheres. Six matched bit for bit. For the primary-donor semi-detached case, the maximum differences were 4.44 × 10⁻¹⁶ in normalized flux and 6.66 × 10⁻¹⁶ W/m² in native flux. [Reference comparison](expansion/parity/README.md) · [Seven cross-host replays](expansion/reports/ada-packaged-input-replays.json) · [Three Cabbage replays](expansion/reports/packaged-input-replays.json)

## Fourier targets and archive limitations

Every new curve stores its original 512 distinct, uniform phases, native and median-normalized fluxes, and 257 one-sided complex Fourier coefficients. Phase zero is superior conjunction. The grid starts at −0.5 and ends at 0.498046875. The largest full-spectrum round-trip error was 1.33 × 10⁻¹⁵ in normalized flux. Among the 201 non-sealed native pilot successes, 16 harmonics gave pooled RMS 0.0028363 and worst error 0.0803385. At 128 harmonics these were 0.0000524 and 0.0017080. Both 96 and 128 recovered all detectable eclipses and introduced none at the specified threshold. Sealed fluxes and spectra have their own shards. [All six orders and eclipse depth, width and timing](expansion/reports/FFT.md) · [Split policy](manifests/splits.json)

The archived 50,638 curves retain their original samples, split labels and metadata flags. The 2,088 archived rows with unresolved provenance stay outside the replay-ready subset. Historical repeated endpoints and nonuniform phase grids remain flagged. Some archived FFT-ready records require explicitly dropping the repeated endpoint. All 2,022 new native outputs have complete replay metadata and half-open grids. Independent checks verified each new array, spectrum, checksum, group assignment and neighborhood exclusion against the parent corpus. [Archived inventory and missing sources](base/v1.0.0/INVENTORY.md) · [Combined coverage](inventory/coverage.csv) · [Verification](inventory/verification.json) · [File checksums](SHA256SUMS)
