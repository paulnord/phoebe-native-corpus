# Inventory for v1.0.0

**50,638 unique native light curves** contain 12,593,106 phase–flux pairs. All targets are Johnson V. **48,550** have complete replay provenance and an FFT-compatible grid. **33,806** of those are in the training partition. The bolometric table supplies physics inputs for these Johnson V simulations.

## Coverage by protected split

| Geometry | Donor | Primary atmosphere | Secondary atmosphere | Train | Development | Diagnostic | Sealed test | Total |
|---|---|---|---|---:|---:|---:|---:|---:|
| contact | — | ck2004 | ck2004 | 1,807 | 358 | 22 | 328 | 2,515 |
| detached | — | blackbody | ck2004 | 1,417 | 371 | 189 | 1,049 | 3,026 |
| detached | — | blackbody | unknown | 0 | 0 | 4 | 3 | 7 |
| detached | — | ck2004 | ck2004 | 27,638 | 3,957 | 243 | 6,663 | 38,501 |
| detached | — | tmap_sdO | ck2004 | 1,044 | 322 | 182 | 846 | 2,394 |
| detached | — | tmap_sdO | unknown | 0 | 0 | 16 | 20 | 36 |
| semi-detached | primary | ck2004 | ck2004 | 1,519 | 214 | 22 | 248 | 2,003 |
| semi-detached | secondary | ck2004 | ck2004 | 1,615 | 238 | 22 | 281 | 2,156 |
| **All** | | | | **35,040** | **5,460** | **700** | **9,438** | **50,638** |
| **Replay- and FFT-ready** | | | | **33,806** | **5,156** | **620** | **8,968** | **48,550** |

The coverage CSV gives exact temperature extrema and readiness for each geometry, donor, atmosphere pair, passband and protected split. Historical split counts can overlap when a curve was copied or reused. [Full coverage](inventory/coverage.csv) · [Historical splits](inventory/original-splits.csv) · [Per-source counts](inventory/sources.csv)

## Temperature and sampling

Temperatures below are in kelvin, rounded to the nearest kelvin.

| Geometry and donor | Primary atmosphere | Primary temperature | Secondary temperature |
|---|---|---:|---:|
| contact | ck2004 | 3,587–24,945 | 3,547–29,732 |
| detached | blackbody | 44,022–144,172 | 3,504–8,488 |
| detached | ck2004 | 3,507–24,836 | 3,506–28,048 |
| detached | tmap_sdO | 44,022–139,321 | 3,501–8,488 |
| semi-detached (primary donor) | ck2004 | 3,560–24,952 | 3,503–29,531 |
| semi-detached (secondary donor) | ck2004 | 3,553–24,555 | 3,509–29,716 |

The archives use **65–513 stored samples** and **64–512 distinct orbital phases**. Of 50,428 uniform full-cycle grids, 36,940 are half-open and ready for an FFT as stored. Of the 48,550 replay-ready curves, 11,610 need an explicit decision to omit a repeated last phase. The 210 nonuniform grazing grids retain the extra eclipse samples. Across all rows, 13,698 repeat an orbital endpoint and 3,530 of these have different stored flux at the two ends. [Counts for all 11 grid configurations](inventory/phase-grids.csv)

## Source reconciliation and splits

- The ordinary run contributed 6,166 distinct successes, including mesh checks, recovered outputs, original sealed evaluations and real-system parameter anchors. The target at each anchor is the native simulated flux.
- Hot-wide contributed 3,000 native successes. Its earlier pilot supplied 238 successful members already present in hot-wide. The independent hot validation supplied 163. The M 3-1 bridge supplied 1,968 successful members and 1,966 unique primary-source targets. Fresh joint-blind evaluations contributed 291.
- The GitHub joint-hot file contains exactly 2,400 hot-wide and 1,200 bridge curves. Their saved parameters, phases, fluxes and split labels matched. Its contribution to the unique curve count is zero. [Upstream joint data](https://github.com/paulnord/phoebe-lab-preview/tree/93dac06423df72c44984ad291edc2a0de043feb0/experiments/joint-hot/data)
- Historical Cabbage detached raw checkpoints, two contact archives, semi-detached archives, boundary and literature-local grids, grazing probes, hot screening, and app regression targets are enumerated by source. 25,894 successful rows in convenience aggregates were matched to native source identities. Native refusals comprise 6,303 distinct records and 7,227 source memberships. A separate 537 candidates were rejected before native calculation. [Source counts](inventory/sources.csv) · [Native refusals](refusals/native-attempts.jsonl.gz) · [Proposal screens](refusals/proposal-screens.jsonl.gz)
- There are 34,175 protected groups. 585 cross original split labels, including 83 that cross historical roles. 225 unique curves have source copies under multiple split labels. Separately, 2,361 curves touch a parent or bridge-anchor relationship across protected partitions. The sealed test partition stays permanently outside training. [Split policy](manifests/split-policy.json) · [Related designs](manifests/related-designs.csv.gz)

## Unresolved evidence

**2,088 rows are outside the replay-ready subset.** All lack originating-host SHA-256 fingerprints for the Johnson V and bolometric tables. The 60 boundary-pilot targets also lack the successful retry mesh. One early Hen 2-11 blackbody screen lacks its mesh, bringing the total to 61. For the 43 early hot screens, the unarchived screening driver leaves the precise normalization, companion atmosphere and several fixed radiative, orbital and exposure settings unresolved. Each affected row lists its unknown fields. [Counts by missing field](inventory/summary.json) · [Source-specific evidence](metadata/sources.json)

The reports for the earlier observed-range and Cabbage-range expansions describe additional simulations. The available checkouts, Cabbage files and GitHub release listings yielded their drivers and published summaries, without an original per-row flux archive for those campaigns. Their reported simulation totals are excluded. [Observed-range study](https://github.com/paulnord/phoebe-lab-preview/tree/main/experiments/observed_ranges) · [Cabbage-range study](https://github.com/paulnord/phoebe-lab-preview/tree/main/experiments/cabbage_ranges)

## Verification

All 50,638 records passed the JSON Schema and independent phase-grid, hash and split checks. Re-reading 57,087 originating memberships reproduced every phase and flux hash. All 48,932 audited source files matched their recorded SHA-256. Nine native replays on Ada covered all three geometries, both semi-detached donors, all three primary atmospheres and both verified table sets. Every stored sample matched at its archived precision. The maximum absolute and RMS differences were both **0**. [Validation counts](inventory/validation.json) · [Per-replay comparisons](replay/results.json)
