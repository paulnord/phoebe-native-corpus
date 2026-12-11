# PHOEBE native light-curve corpus v1.1.0

Version 1.1.0 combines the 50,638 v1.0.0 targets with 2,000 new native light curves, for 52,638 primary examples. It preserves the versioned archive and its sealed assignments under `base/v1.0.0`. The combined index gives each curve a stable ID, protected group, split and compressed shard location. The inventory reports 22 additional successful siblings of incomplete atmosphere pairs. [Inventory](INVENTORY.md) · [Combined index](manifests/curves.csv.gz) · [Coverage](inventory/coverage.csv)

## Read the data

Run Python from this directory. The loader uses the standard library. Its default selects replay-ready training curves in the combined primary corpus.

```python
from load_corpus import get_fft, iter_curves, metadata_for

row = next(iter_curves(partition="train", expansion_only=True))
stars = row["inputs"]
print(row["source_id"], stars["geometry"], stars["primary"]["teff_K"])
print(stars["radius_constraint"], row["split"]["group_id"])
print(metadata_for(row)["physics_commit"])
phase = row["phase"]
native_flux = row["flux_native_W_m2"]
relative_flux = row["flux"]
spectrum = get_fft(row["curve_id"])
```

Select `development` or `sealed_test` explicitly for evaluation. The original archive also has a diagnostic partition. The combined index marks supplementary successes with `membership=partial_group` and `training_allowed=0`. Set `include_supplementary=True` to inspect these within their original partition, or use `get_curve(curve_id, partition=...)` for individual lookup. Sealed flux and Fourier files stay under their own directories. [Split manifest](manifests/splits.json) · [Protected groups](manifests/groups.csv.gz)

## Physical and numerical conventions

Each expansion curve has 512 distinct phases in increasing order from −0.5 to 0.498046875 in steps of 1/512. Zero is the pinned PHOEBE superior-conjunction epoch. The raw target is native flux in W/m². The relative target divides all 512 values by their common median and retains full binary64 precision. Exposure time and integration, passband luminosity convention, attenuation, irradiation, atmospheric composition, darkening, spin, spots, third light and numerical mesh settings are explicit in the curve or its versioned metadata.

`inputs.radius_constraint` contains the independent size parameters. The detached coordinates specify radii divided by the relative semimajor axis. A semi-detached donor fills its critical lobe and the free component uses a specified fraction of its own exact Roche lobe. The contact calculation solves for both equivalent radii from the fill-out factor. Resulting radii and orbital scale appear under `derived`. The native parameter readback, input arguments, actual atmosphere selectors and host profile accompany every new curve. [Curve schema](schema/curve.schema.json) · [Generation metadata](expansion/metadata/sources.json)

The FFT target is the one-sided complex discrete Fourier transform of `flux`, divided by 512. It includes DC and the Nyquist bin. The phase origin of every Fourier bin is the first stored sample at phase −0.5. The coefficients use the usual negative-exponential forward transform. To reconstruct a curve, multiply the complex coefficients by 512 before applying NumPy's default inverse real FFT.

```python
import numpy as np

c = np.asarray(spectrum["real"]) + 1j * np.asarray(spectrum["imaginary"])
restored = np.fft.irfft(512 * c, n=512)
assert np.allclose(restored, relative_flux, rtol=0, atol=2e-12)
```

Array hashes use contiguous little-endian IEEE binary64. Spectrum hashes use little-endian complex128 in ascending harmonic order. The stored Fourier targets cover the expansion. Original v1.0.0 sampling and targets retain their original layout and precision. [FFT schema](schema/fft.schema.json) · [Pilot reconstruction and eclipse metrics](expansion/reports/FFT.md)

## Sampling and validation

The design, partition cells, Sobol seeds, candidate IDs, reference tolerances and same-stratum replacement order were frozen before dispatch. All original curve designs, including sealed ones, participated in the input-only nearest-neighbor exclusion. New neighborhoods use a single partition. Atmosphere variants and inclination triplets share parent IDs. The four temperature-bridge bins have independent budgets, including 100 dedicated training slots and 24 fresh holdout slots. [Sampling plan](expansion/plan/freeze.json) · [Candidate pool](expansion/plan/candidates.jsonl.gz) · [Bridge table probes](expansion/plan/bridge-table-probes.jsonl.gz)

Cabbage assigned one physical group per lease. Each host used one BLAS thread per worker. The dispatcher measured CPU activity and free memory, accounted for existing work, and reserved capacity for other users. Workers checkpointed each outcome atomically. Group receipts carry the frozen job hash and member-set checksum. The coordinator verified each result before counting its stable ID. A coordinator restart reattached outstanding leases to the original hosts. [Host timings](expansion/reports/hosts.json) · [Capacity log](expansion/reports/host-capacity.jsonl.gz) · [Reference parity](expansion/parity/README.md)

For independent verification, run `python3 verify_expansion.py --schema` with NumPy, SciPy and jsonschema installed. It checks the baseline files, combined index, new physical groups, original phase and flux hashes, Fourier reconstruction, and exclusion distances. Seven independent native replays on Ada also compare the packaged physical inputs against the raw and normalized flux saved on the generating host. [Verification results](inventory/verification.json) · [Cross-host packaged-input replays](expansion/reports/ada-packaged-input-replays.json) · [File checksums](SHA256SUMS)
