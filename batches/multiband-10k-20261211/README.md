# Paired multiband PHOEBE simulations

This batch contains 100,000 native light curves for 10,000 independently sampled binary settings. Each setting has ten energy-weighted passbands in the same order in every shard. The earlier corpus supplies the Johnson V comparison and the sampling envelopes. [Parent sampling release](https://github.com/paulnord/phoebe-native-corpus/tree/025ceb9ba5ae3dd75df7f15bdc7f09eaa7f976f7/batches/v1.2.0-batch)

| Family | Filters |
|---|---|
| Johnson | V, U, B, J |
| SDSS | g, r |
| Cousins | I |
| Gaia DR3 | BP, RP |
| TESS | T |

`index/{train,development}.csv.gz` maps each curve ID to a file in `records/<split>/`, a zero-based design row and a zero-based band row. Read NPZ files with `allow_pickle=False`. `flux_native_W_m2[i,b,:]` is the binary64 PHOEBE output. Divide it by `normalization_native_W_m2[i,b]` for relative flux. The phase array contains all 512 original samples from −0.5 to 0.5−1/512, with zero at superior conjunction. `metadata[i]` is JSON containing the realized physical settings and constraints, code and atmosphere-table fingerprints, observation settings, group and sampling provenance for all ten bands. The passband axis supplies the observation's filter. The primary passband luminosity was fixed to 4π W at 1 m in each passband. This convention supports comparisons of relative light-curve shape. Calibrated colors or magnitudes require a common physical flux calibration across filters.

The sampling targets were 1,500 systems apiece for broad detached, contact, primary-donor semi-detached, secondary-donor semi-detached and hot-primary binaries, plus 1,250 apiece in the M 3-1 overlap and eccentric grazing regions. Train and development targets were 80% and 20%. Each setting and all its bands share one protected group. The single grazing inclination is sampled from the outside, near or inside proposal in the prior release. Those names describe the proposed geometry. Native photometry determines whether the eclipse is visible. The low-mass-ratio diagnostic corner from the earlier release had no usable quota and was excluded from this comparison.

The design uses scrambled Sobol draws, frozen neighborhood ownership and split-aware distances to previously published physical settings. The sampling directory records the ordered candidates, seeds, guard distances and refused native attempts. The summary reports achieved coverage, temperatures, hosts and within-system passband differences. Only successful ten-band panels enter the corpus. A reserve may replace a refusal in the same region and split.

## Implications for training

The earlier four-model schema has a single Johnson V feature. The new schema gives each measured passband a categorical indicator. To combine the old V curves with this batch, encode their known Johnson V setting in that same feature order. Train and score all models with the identical physical-group split. A binary with ten passbands contributes one independent physical setting. Balance by physical group and report per-band results, with separate hot and grazing metrics, alongside the historical V benchmark. Suitability for an unrepresented filter requires additional filter-specific simulations and validation.

PHOEBE 2.5.4 computes each band on the same binary and phase grid using the recorded atmosphere and limb-darkening prescription. The blackbody-primary branch retains the prior manual linear limb-darkening law, including its fixed coefficient across bands for a given system. The extra passband tables were retrieved with CK2004, blackbody and TMAP-sdO content. Extinction is zero. Table retrieval URLs, content lists and SHA-256 fingerprints are in the provenance directory. The Johnson V and bolometric tables are regime-specific and match the earlier corpus. [PHOEBE passband tables](https://phoebe-project.org/tables/pbs)

`provenance/pilot.json` compares three reference systems across all four hosts and against the archived Johnson V curves. `summary.json` reports peak per-system deviations from V in median-normalized flux. `SHA256SUMS` covers the complete batch.
