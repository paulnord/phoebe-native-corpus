# PHOEBE native light-curve corpus

Version 1.0.0 contains **50,638 unique, successful native PHOEBE simulations** of eclipsing binaries in Johnson V. Each example pairs named stellar and orbital parameters with an array of orbital phases and the corresponding relative fluxes. Of these, **33,806 are replay-ready, FFT-compatible training examples**. The corpus also preserves 6,303 distinct simulator refusals in their own files. [Inventory](INVENTORY.md) · [Full coverage table](inventory/coverage.csv) · [Curve schema](schema/curve.schema.json)

## Load a curve

Clone the tagged release and run Python from the repository directory. Reading curves requires only the Python standard library.

```sh
git clone --branch v1.0.0 --depth 1 https://github.com/paulnord/phoebe-native-corpus.git
cd phoebe-native-corpus
```

```python
from load_corpus import iter_curves

row = next(iter_curves())
orbit = row["inputs"]
print(orbit["geometry"], orbit["period_d"], orbit["q_M2_over_M1"])
print(orbit["primary"]["teff_K"], orbit["secondary"]["atmosphere"])
print(row["observation"]["passband"], row["split"]["group_id"])
phase, relative_flux = row["phase"], row["flux"]
print(len(phase), min(relative_flux), max(relative_flux))
```

The default iterator opens replay-ready rows of the protected training partition. Select a partition explicitly with `partition="development"`, `"diagnostic"`, or `"sealed_test"`. Set `replay_ready=False` to include rows with unresolved metadata. Use `get_curve(curve_id, partition=...)` for a lookup by stable ID. Treat that ID as opaque. The two public array hashes can be recomputed directly from the record. The compressed CSV index contains physical coordinates, split flags and the shard and one-based line number for every curve. [Loader](load_corpus.py) · [Curve index](manifests/curves.csv.gz)

## Physical inputs and target

- **Orbit and masses.** Period is in days. Inclination, longitude of the ascending node, and argument of periastron (`omega_deg`, PHOEBE `per0`) are in degrees. An inclination of 90° is edge-on. Masses use solar masses and `q_M2_over_M1` is secondary divided by primary. On replay-ready rows the native epoch is superior conjunction in model days. Source design epochs, where available, appear under `original_fields.source_epoch_d` in the membership manifest.
- **Geometry.** `inputs.radius_constraint` specifies the independent size inputs. Detached runs take two volume-equivalent radii divided by the relative semimajor axis. A semi-detached donor fills its critical lobe. The other star takes either its radius divided by the semimajor axis or its radius divided by its own critical lobe radius. Contact runs take the common-envelope fill-out factor. `derived` gives both resulting radii in solar radii and in units of the semimajor axis, the secondary mass, orbital scale and applicable envelope potential. The replay routine sets only the independent size inputs.
- **Stars and radiation.** Each component carries its temperature in kelvin, atmosphere selector, applicable composition, spin ratio and orientation, surface shape, bolometric gravity darkening and irradiation efficiency, and passband and bolometric limb-darkening settings. The source temperature ratio and both component temperatures are available. `ck2004` uses abundance in dex. `tmap_sdO` uses log₁₀(He/H) by number. `blackbody` runs with the pinned hot driver use manual linear primary passband limb darkening with coefficient 0.03. The component and common-envelope abundance fields distinguish the applicable constraint. Spot lists and third light are explicit.
- **Numerical setup.** Each row carries its passband, exposure duration and integration, phase convention, normalization, mesh setting and calculation methods. Use `metadata_ref` as a key into the source registry for the simulator commit, PHOEBE version, table SHA-256 hashes, driver and run-manifest fingerprints. `factory_settings_ref` gives PHOEBE 2.5.4 geometry-specific factory settings with units. The early hot screening records mark unverified settings individually. [Source registry](metadata/sources.json) · [Table evidence](metadata/table-evidence.json)
- **Native target.** `phase` and `flux` preserve the source coordinate order and precision. Where older checkpoints saved just sample counts, the generator's exact grid formula is recorded in `phase_grid.origin`. Array hashes use contiguous little-endian IEEE 754 binary64 values. Native auxiliary horizon or continuum arrays have separate keys. The 24 app-grid validation rows and one regression fixture preserve their archived native model scale. Observations, noisy demo measurements, preview predictions and fitted coefficients are outside the target set. [Field definitions and units](schema/curve.schema.json)

The `unknown` list identifies missing evidence. A null value outside that list can mean that a parameter does not apply, such as a detached donor or a blackbody composition. The source registry explains which original record is missing. A general PHOEBE factory snapshot does not establish the settings of an unversioned driver.

### Flux normalization

| `observation.flux_normalization` | Operation on native flux |
|---|---|
| `median_all` | Divide by the median over all stored samples. |
| `median_all_round_9` | Divide by the all-sample median, then round to nine decimal places as archived. |
| `median_excluding_last` | Divide by the median of all samples except the last, retaining the last sample in the target. |
| `median_all_times_archived_scale` | Divide by the all-sample median, then multiply by `native_auxiliary.flux_multiplier`. |
| `median_only_horizon_global_49` | Divide by the median of the separate only-horizon model at the 49 original global phases. |
| `relative_median_selection_unknown` | Relative flux was archived. The samples used to select the normalization remain unknown. |

### Phase grids and FFT selection

Every row retains both endpoints if the source saved them. `distinct_orbital_phases` counts coordinates modulo one cycle. `fft_grid_ready` marks uniform full-cycle coverage. `fft_ready` also requires complete replay provenance. The loader's `fft_only=True` applies this criterion within the requested partition. To prepare arrays for an FFT, explicitly omit the last coordinate only when it repeats the first orbital phase. The stored fluxes at those two samples can differ. Selection and slicing below operate on the loaded example.

```python
row = next(iter_curves(fft_only=True))
phase, relative_flux = row["phase"], row["flux"]
if row["phase_grid"]["repeated_orbital_endpoint"]:
    phase, relative_flux = phase[:-1], relative_flux[:-1]
assert len(phase) == row["phase_grid"]["distinct_orbital_phases"]
```

## Splits and provenance

Preserve `split.group_id` and the shipped partitions in downstream work. Sealed groups are permanently excluded from training. A group containing several historical roles inherits the most restrictive role in the order sealed test, development, diagnostic, training. Historical calibrations stay in development unless a group has a stricter assignment. Original atmosphere pairs, marked slider sweeps, shared native systems and identical physical designs stay together. Historical labels survive in the memberships, including cases where an old combined fit consumed a calibration row. [Group manifest](manifests/groups.jsonl.gz) · [Original source memberships](manifests/source-memberships.jsonl.gz)

Copies with matching native settings and both arrays share a curve ID. Distinct atmosphere, passband, mesh or phase runs retain separate records. For grouping, equivalent representations of the same binary are also compared to 12 significant digits in matched units, ignoring periastron orientation only for circular orbits. Separate sampled designs near a parent or along a bridge can remain in different partitions. Their relationships and both endpoints are recorded for experiments requiring parent-disjoint partitions. [Parent and bridge relationships](manifests/related-designs.csv.gz)

Source names in the registry join to the primary and alias memberships. Original paths are relative to the Cabbage account home (`~/`). Each source-file record includes bytes and SHA-256. The historical aggregate manifest resolves copies using original source IDs, modes and both arrays, including constant curves shared by physically distinct designs. Raw preview collections and archived copies are enumerated in the audit. [Source files](manifests/source-files.csv.gz) · [Aggregate memberships](manifests/aggregate-memberships.jsonl.gz) · [Archive audit](manifests/archive-audit.json)

## Verify and replay

Run `python3 verify.py` from the checkout to verify file and array hashes, indexed rows, coverage, groups and original held-out membership. `python3 verify.py --schema` additionally validates every curve with the optional Python `jsonschema` package. For a byte-level check alone, run `sha256sum --check --quiet SHA256SUMS`. [Release checksums](SHA256SUMS) · [Audit results](inventory/validation.json)

For one native replay, save a selected record with `json.dump(row, ...)` and run `python replay/run.py selected-row.json metadata/sources.json` in a PHOEBE 2.5.4 environment with the indicated tables installed. For the extended hot tables, set `PHOEBE_PBDIR` to the matching local table directory before starting Python. The script checks both table digests and prints the numerical comparison. The ordinary runs use the archived low-temperature Planck correction, whose source and upstream license are included under `replay/upstream/`. [Sample results from Ada](replay/results.json) · [Replay script](replay/run.py) · [Upstream license](replay/upstream/LICENSE)

The upstream Python patch carries its accompanying GPL license. A separate license for the dataset is unspecified in v1.0.0.
