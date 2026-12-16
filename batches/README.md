# Native sampling batches

Each batch has its own parameter manifest, native curves, protected groups, sealed split and checksums. The v1.1.0 corpus and the sampling batch can be loaded independently. [v1.1.0 corpus](https://github.com/paulnord/phoebe-native-corpus/releases/tag/v1.1.0)

| Batch | Usable curves | Training | Development | Sealed | Coverage |
|---|---:|---:|---:|---:|---|
| [v1.2.0-batch](v1.2.0-batch/) | 2,562 | 2,042 | 460 | 60 | Broad ordinary and hot binaries, M 3-1 atmosphere pairs, eccentric grazing triplets |
| [Ten-band design](multiband-10k-20261211/) | 100,000 | 80,000 | 20,000 | — | Ten filters on 10,000 binary settings |
| [Survey extension](survey3-20261215/) | 30,000 | 24,000 | 6,000 | — | OGLE-IV I, Gaia DR3 G and Kepler/K2 on the same 10,000 settings |
| [2MASS J, H and Ks plus INT/WFC i](2mass-wfc-20261216/) | 40,000 | 32,000 | 8,000 | — | Same 10,000 settings and protected groups |
| [Cousins R and SDSS u, i and z](filters-20261216/) | 40,000 | 32,000 | 8,000 | — | Same 10,000 settings and protected groups |

For coverage plots, download the compressed parameter CSV and select `membership == "quota"`. The file also includes 48 supplementary blackbody curves whose TMAP partners were refused. [Parameter CSV](https://github.com/paulnord/phoebe-native-corpus/releases/download/v1.2.0-batch/parameters.csv.gz) · [Field definitions](v1.2.0-batch/PARAMETERS.md) · [Inventory](v1.2.0-batch/INVENTORY.md) · [Release and downloads](https://github.com/paulnord/phoebe-native-corpus/releases/tag/v1.2.0-batch)

## Read the complete 21-band panel

[read_21.py](read_21.py) streams the ten-band design with the survey, optical and 2MASS plus INT/WFC i extensions. The panel contains 210,000 distinct native curves for 10,000 binaries, with 8,000 training and 2,000 development settings. The three Ou 5 presets and the independent evaluation panels are outside this sample. The development notebook does not need this download.

Check out the four batch directories listed in the reader and run `python3 read_21.py` from `batches/` with NumPy installed. The check covers all four phase grids, applied driver inputs, group and neighborhood roles, positive flux, median normalization, unique curve IDs and V references. Each batch also provides `SHA256SUMS` for file integrity.

```python
from read_21 import panels

row = next(panels("development"))
j = row["passbands"].index("INTWFC:i")
phase = row["phase"]
native_flux = row["flux_native_W_m2"][j]
relative_flux = native_flux / row["normalization_native_W_m2"][j]
```

Keep every filter and related binary in a neighborhood on the same side of a split. The metadata for each contributing batch records its response, detector weighting and native settings. See the atmosphere notes below when interpreting coverage near grid boundaries.

## Separate local experiments

[Ou 5 neighborhood](ou5-local-20261216/) adds 5,103 synthetic curves for native slider samples and local interpolation checks. Exclude this neighborhood from the 10,000-system benchmark.

## Atmosphere coverage for the December 16 paired extensions

The [production warning log](atmosphere-warnings-20261216.csv) records the group ID, worker host, module and warning for each affected dispatch. The optical study covers Cousins R and SDSS u, i and z. The infrared study covers 2MASS J, H and Ks plus INT/WFC i. All flux arrays in the two additions are finite and strictly positive. Every native panel records its applied atmosphere settings.

The paired calculation retains the original PHOEBE atmosphere configuration, including linear atmosphere extrapolation with a maximum fraction of 0.25, nearest limb-darkening extrapolation and blackbody blending near grid boundaries. The named atmosphere identifies the configured grid. It does not guarantee that every point on a deformed or heated star falls inside that grid. No failed case was rerun under a substitute atmosphere or passband.

PHOEBE 2.5.4 recorded log-of-zero warnings while evaluating intermediate blackbody intensities for blending. Astropy also reported an invalid intermediate multiplication in two optical and four infrared jobs. In total 1,253 optical settings and 989 infrared settings had at least one recorded runtime warning in the main dispatch. The warnings refer to joint calculations and do not identify a unique band or surface element. This log excludes qualification and pilot runs. A missing warning is insufficient evidence that no blending occurred. The separate Ou 5 sample uses its own explicit configuration with extrapolation and blending disabled.
