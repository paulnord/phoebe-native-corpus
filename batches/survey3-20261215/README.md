# Three survey passbands on the ten-band design

This extension adds 30,000 native PHOEBE 2.5.4 curves for the same 10,000 binaries as the [ten-band parent](https://github.com/paulnord/phoebe-native-corpus/tree/c55e3b5ace11ee742a67e9beff1b92c3b239541e/batches/multiband-10k-20261211). The files add a filter axis to each existing system. Their union has **10,000 independent settings and 130,000 curves**. Use the same protected assignment for every filter.

| Band index | PHOEBE identifier | Dataset | Train | Development |
|---|---|---|---:|---:|
| 0 | `OGLE-IV:I` | `observed_lc` | 8,000 | 2,000 |
| 1 | `GaiaDR3:G` | `gaia_lc` | 8,000 | 2,000 |
| 2 | `Kepler:mean` | `kepler_lc` | 8,000 | 2,000 |

[Coverage by geometry and atmosphere](summary.json) · [Table URLs, contents and SHA-256](provenance/table-manifest.json) · [Native failures](provenance/native-failures.json) · [Pilot checks](provenance/pilot-check.json) · [Checksums](SHA256SUMS)

## Read one system

Run in this directory with Python and NumPy. The example joins a survey panel to the corresponding ten-band record in the same checkout. Omit `parent=True` to use only this extension.

```python
from read_survey import panels
record = next(panels("train", parent=True))
phase = record["phase"]
raw = record["flux_native_W_m2"]
relative = raw / record["normalization_native_W_m2"][:, None]
index = record["passbands"].index
delta_G = relative[index("GaiaDR3:G")] - relative[index("Johnson:V")]
```

Each compressed NumPy shard matches the parent by split, filename, row and group ID.
The [training index](index/train.csv.gz) and [development index](index/development.csv.gz) also contain the parent Johnson V ID. `curve_id` is unique per system and band. The group, neighborhood, source partition and variant are unchanged. The `metadata` field is a JSON string per system. It records the original physical inputs, fitted constraints, readbacks, native software and table fingerprints, passband mapping, host and raw-flux hashes. Load with `allow_pickle=False`.

The binary64 native grid is `arange(512)/512 - 0.5`, with phase zero at superior conjunction. The first sample is −0.5, the last is 0.498046875. There is no rotation, duplicate endpoint or exposure convolution. The binary64 flux in W/m² and each band's 512-sample median are stored separately. The primary luminosity convention is 4π W per band at 1 m. Use the relative curves to compare shapes. A common physical calibration is required for absolute colors.

## Native evidence and limitations

Before the full run, [nine training systems](provenance/pilot.json) were replayed on Cabbage, Ada, Boole and Somerville with a separate solve per band and a shared three-dataset solve. All 108 survey curves agreed sample for sample. All 36 control curves matched the original Johnson V records. The cases cover contact, both semi-detached donors, broad detached, eccentric grazing, and blackbody and TMAP-sdO primaries in the broad hot and M 3-1 ranges. The ordinary models use CK2004. Every hot system has a CK2004 companion. The blackbody primary uses the original per-system manual linear limb darkening. All filters use their own energy-weighted PHOEBE response. None use Cousins I, Gaia BP/RP or V as a substitute.

No sampled combination was unsupported in the pilot. The full run retains the original settings without redrawing a failed group. The [summary](summary.json) and [failure log](provenance/native-failures.json) give the final counts. This sample does not cover two-blackbody pairs. The Kepler response is shared with K2. These are instantaneous, undiluted predictions. Observed light curves may require exposure integration, aperture contamination corrections, or both.

## Verification and replay

```sh
sha256sum --quiet -c SHA256SUMS
python read_survey.py --parent
```

The [production worker](method/joint.py) adds three native light-curve datasets to the original binary. It checks the actual filter IDs, grid, times, fluxes, pinned drivers and table profiles, and records the libphoebe fingerprint. The [single-filter reference](method/panel.py) runs V and the three survey bands in sequence. The independent [test worker](method/blind.py) solves those four bands jointly and was checked on [the same training pilot](provenance/blind-pilot.json).

To rerun the generation, stage `method/` as `software/` and `provenance/` as `inputs/` under a work directory. Provide `pb-ordinary/` and `pb-hot/` with the exact parent V and bolometric profiles from `method/common.py` and the three files listed in the table manifest. Use the [original ordered proposals and reserves](../multiband-10k-20261211/sampling) filtered to the 10,000 accepted group IDs in the parent index. From a PHOEBE 2.5.4 environment, feed one JSON group per line to `python software/joint.py ordinary` or `python software/joint.py hot` according to the group's regime. Each `PANEL` line contains a JSON result. Decode a successful base64 payload as `checkpoint/<group_id>.npz` and record any refusal in `checkpoint/<group_id>.failure.json`. [pack.py](pack.py) checks original readbacks and builds the indexed shards from this checkpoint directory. It reports incomplete panels explicitly.
