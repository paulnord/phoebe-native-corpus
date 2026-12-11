# Native PHOEBE sampling batch v1.2.0

This standalone batch extends the sampling in corpus v1.1.0, commit `3165c1cd083bd50be4d1b68e70fbb62d4e73fb3b`. Each native target has 512 distinct orbital phases in Johnson V and a full named physical input vector. The frozen plan targets 2,000 broad curves and 600 targeted curves. The inventory reports realized counts and shortfalls. [Inventory](INVENTORY.md) · [Parameter guide](PARAMETERS.md)

## Plot the coverage

Download the compressed parameter CSV to work with the entire batch without its light curves. It contains one row per successful native calculation, including successful members of incomplete groups. `R1_over_a` and `R2_over_a` are actual volume-equivalent radii from PHOEBE. Use `fillout_factor` when replaying a contact system, or the donor and `free_lobe_fraction` for a semi-detached system. [Realized parameters](manifests/parameters.csv.gz) · [Status and checksum](manifests/parameters-status.json) · [Parameter extrema](reports/parameter-extrema.csv)

```python
import pandas as pd

params = pd.read_csv("manifests/parameters.csv.gz")
train = params.query("membership == 'quota' and partition == 'train'")
train.plot.scatter(x="T1_K", y="R1_over_a", logx=True, alpha=0.4)
```

`group_id` identifies an independent parent. Inclination variants and atmosphere pairs share this ID and their partition. Physical configuration IDs include inclination and exclude the atmosphere selector. The 30 low-q shallow-contact diagnostics have their own partition and attempt budget. Supplementary rows retain their protected partition. The standard loader defaults to primary training records. [Protected groups](manifests/groups.csv.gz) · [Split and replacement policy](expansion/plan/freeze.json) · [Quota accounting](reports/quotas.csv)

## Read a curve and its spectrum

```python
from load_batch import get_curve, iter_parameters

entry = next(iter_parameters("development"))
curve = get_curve(entry["curve_id"], partition="development")
fft = get_curve(entry["curve_id"], partition="development", fft=True)
phase, native_flux = curve["phase"], curve["flux_native_W_m2"]
```

The phase array is `−0.5 + k/512` for k from 0 to 511. The original native flux uses W/m². The relative flux divides all 512 samples by their common median. The derived Fourier target stores the real and imaginary components of `rfft(relative_flux)/512` in ascending harmonic order, including DC and Nyquist. The Fourier origin is the first stored phase. Sealed native arrays, Fourier targets and detailed eclipse results occupy separate shards. [Curve schema](schema/curve.schema.json) · [FFT schema](schema/fft.schema.json) · [Native code and table provenance](expansion/metadata/sources.json)

## Verify and replay

Run `sha256sum --quiet --check SHA256SUMS` in the bundle directory. With NumPy, SciPy and jsonschema installed, `python3 verify.py --base /path/to/v1.1.0` independently checks schemas, flux and Fourier hashes, geometry constraints, split exclusion against every baseline curve, attempted designs and all rejected Sobol draws. Each host's numerical profile, table hashes and eight reference comparisons are archived. The independent Ada replays use only named physical inputs, observation settings and stored phases. [Verification](reports/verification.json) · [Host parity](expansion/parity/summary.json) · [Native replay discrepancies](reports/independent-replays.json)

To replay an individual row, save the decoded native curve as JSON and run `python replay/run.py row.json expansion/metadata/sources.json` in the pinned PHOEBE 2.5.4 environment. Select the matching ordinary or hot table directory before starting Python. Somerville's numerical dispatch settings are in its host profile. [Somerville runtime](expansion/parity/somerville/runtime.json) · [Baseline repository](https://github.com/paulnord/phoebe-native-corpus/tree/v1.1.0)
