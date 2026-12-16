# 2MASS J, H and Ks plus INT/WFC i on the protected binary sample

This batch adds **40,000 native curves** on the [same 10,000 binary settings](https://github.com/paulnord/phoebe-native-corpus/tree/c55e3b5ace11ee742a67e9beff1b92c3b239541e/batches/multiband-10k-20261211). Protected group and neighborhood IDs, physical inputs and the original training and development assignments are unchanged. No independent tests or measured observations are included in these training panels.

| Index | Native passband | Train | Development |
|---|---|---:|---:|
| 0 | `2MASS:J` | 8,000 | 2,000 |
| 1 | `2MASS:H` | 8,000 | 2,000 |
| 2 | `2MASS:Ks` | 8,000 | 2,000 |
| 3 | `INTWFC:i` | 8,000 | 2,000 |

[Coverage by geometry and atmosphere](summary.json) · [Responses and checksums](provenance/responses.json) · [Failures](provenance/native-failures.json) · [Pilot checks](provenance/pilot-check.json) · [File checksums](SHA256SUMS)

## Read one system

Run in this directory with Python and NumPy. Set `parent=True` to join the ten original passbands by whole system, including the exact reference V curve. Other extensions can be joined by `group_id` and `parent_V_curve_id`.

```python
from read_filters import panels
record = next(panels("train", parent=True))
i = record["passbands"].index("2MASS:J")
phase = record["phase"]
flux = record["flux_native_W_m2"][i]
relative = flux / record["normalization_native_W_m2"][i]
```

Run `sha256sum -c SHA256SUMS` and `python3 read_filters.py --parent` for file and row verification. Each little-endian float64 light curve has 512 unique points at `k/512 − 0.5`, starting at −0.5 with superior conjunction at zero. These instantaneous fluxes use the parent's physical and numerical settings. The normalization is the per-band median. Preserve the original sampling limitations when comparing systems. Every band and related setting must stay on the same side of any split.

## Native calculation

Use the wavelength and relative spectral response from the [IPAC 2MASS All-Sky documentation](https://www.ipac.caltech.edu/2mass/releases/allsky/doc/sec6_4a.html). The response already includes the photon conversion. Integrating it against wavelength density with PHOEBE energy weighting applies that factor once. The tabulated samples use micrometres and linear interpolation. The local tables include angle-dependent CK2004 and TMAP sdO intensities from the SHA-256 verified PHOEBE archives. The recorded independent quadrature check covers the spectra and angular samples for each table. Johnson J retains its original identity and weights.

For INT/WFC i the [ING response](https://www.ing.iac.es/astronomy/instruments/wfc/int_wfc_i.txt) gives throughput in angstroms. Use photon weighting with this response. The full grid has the same 41 transmission samples as the restricted Ou 5 response. It is a distinct band from SDSS i and Cousins I.

All four [native FITS tables](tables/) are included for replay. Reading the corpus requires only NumPy. To rebuild the 2MASS tables from spectra, save the three IPAC source pages under `inputs/` as `ipac-1.html`, `ipac-2.html` and `ipac-3.html` in J, H and Ks order. Verify the original page hashes against `response_source_sha256`. The numerical response files are stored separately in `provenance/`. The notebook uses its own checked copies of the small FITS tables.

The [J qualification](provenance/j-qualification.json) preceded the [H, Ks and INT/WFC i qualification](provenance/hk-qualification.json). For these cases, the metadata records both calls and the original per-band dataset labels. The final shared-mesh comparison used separate training IDs. No previously verified J result was replaced.

Cabbage coordinated the work. Ada, Boole, Somerville and Cabbage each ran nine common settings. All passed the relative tolerance of 1e−8 for host agreement and shared-mesh versus separate calculations. The full dispatch allocated single-core workers according to available CPU and memory. Resume checks verified completed results before skipping them. The [host capacity](provenance/capacity.json), [final status](provenance/status.json) and per-row metadata retain the execution record. There were no native failures in this batch. All six model families are represented. The standard families have CK2004 primaries and companions, and the two hot detached families use a blackbody or TMAP sdO primary with a CK2004 companion.

The [native drivers](method/) record the implementation used on the cluster. For new calculations, stage them as `software/` and the metadata as `inputs/`, set `MB_BATCH` to the parent folder and use PHOEBE 2.5.4. Supply the pinned Johnson V and bolometric files under the two numerical profiles as in [setup_tables.py](method/setup_tables.py). The deployment paths, hostnames and interpreter paths in the dispatch scripts describe this run. Adapt those locations to your machine. `pack.py` verifies the original assignments, applied inputs, native settings, grid and file hashes when building the aligned shards from checkpoints.
