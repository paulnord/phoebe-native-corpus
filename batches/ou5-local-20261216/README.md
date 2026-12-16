# Synthetic Ou 5 neighborhood and native preview samples

This separate experiment contains **5,103 new PHOEBE curves**. Keep this entire neighborhood together if combining with a larger corpus. The systems are close variants of one physical configuration. These results measure behavior nearby and cannot establish performance on unrelated stars. The protected 10,000-setting sample is unchanged.

The [native archive](native.zip) contains absolute instantaneous flux in W m⁻² on 512 phases, with superior conjunction at zero. Every row includes the exact physical settings, host, bands, PHOEBE version and numerical mesh. [Read and verify](read_native.py) the archive with `python3 read_native.py`. The [index](index.json) records counts, checksums, host assignments and any failures. Use `sha256sum -c SHA256SUMS` for file integrity. Only model flux is present. The measured light curves, observing times and exposure metadata remain outside calibration, selection and validation.

## Native samples

The [grid](inputs/grid.json) spans 41 inclinations from 79.1° to 85.1° around each of three physical presets. They differ in bolometric heating efficiency. The values 0.67, 0.78 and 0.97 belong to the g, r and i starting models respectively. Switching the comparison band holds all physical inputs fixed. A sample has 23 filters except for the three central cases. Each of those omits the matching high-resolution native curve already archived in PHOEBE Lab. This gives 2,826 new native samples. The [browser manifest](browser-manifest.json) records where the existing curves supply those three central display samples.

The [responses](responses.json) give the sources, weighting and exact table digests. The [ING filter samples](https://www.ing.iac.es/astronomy/instruments/wfc/performance.html#throughput) use photon weighting. The three 2MASS tables take [IPAC](https://www.ipac.caltech.edu/2mass/releases/allsky/doc/sec6_4a.html) spectral responses with the photon factor already included and take energy weighting in PHOEBE. All other bands here have the photon weighting used by the live Ou 5 configuration. Changing passband does not change atmosphere, gravity darkening, heating or distance. For the general binary corpus use the weighting in that batch. Johnson J is a separate passband.

## Local interpolation study

The [plan](protocol.md) and [design](inputs/design.json) specify 63 calibration settings, 36 development settings and 48 reserved settings. Each complete design row has all 23 bands. No local interpolation qualified for release on development. The 48 final settings are reserved and uncomputed. See [development scores](development-scores.csv). The archived light curves and nearby inclination grid are independent of model selection. No interpolation between different physical settings is needed to replay a grid sample.

## Numerical checks

The [four-host pilot](inputs/pilot.json) compares every band against Cabbage. Somerville's initial run without the parent CPU profile disagreed and was excluded. Using the same numerical profile as the parent removed the discrepancy. The [individual calculations](inputs/runtime-check.json) checked every band against the joint mesh on 30 phases. Their reference driver is `runtime-at-check.py`. The [worker](worker/native.py) uses the Ou 5 configuration, pinned bolometric table, 600 triangles per star and PHOEBE 2.5.4. Cluster-specific paths describe this run. The driver archive contains no input photometry.
