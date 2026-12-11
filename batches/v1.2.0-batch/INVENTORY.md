# Native PHOEBE sampling inventory

**2,562 usable curves** were generated from 2,031 independent parents and 2,231 binary configurations when inclinations are counted separately. The batch filled 1,962 of 2,000 broad slots and all 600 targeted slots. The training split contains 2,042, development 460, and sealed evaluation 60. [Flux-free parameters](manifests/parameters.csv.gz) · [Parameter guide](PARAMETERS.md) · [Protected groups](manifests/groups.csv.gz)

| Region | Train | Development | Sealed | Independent parents | Total |
|---|---:|---:|---:|---:|---:|
| Ordinary detached | 320 | 80 | 0 | 400 | 400 |
| Contact | 320 | 80 | 0 | 400 | 400 |
| Semi-detached, primary donor | 320 | 80 | 0 | 400 | 400 |
| Semi-detached, secondary donor | 320 | 80 | 0 | 400 | 400 |
| Hot detached, paired | 282 | 80 | 0 | 181 | 362 |
| M 3-1 to existing hot coverage, paired | 240 | 30 | 30 | 150 | 300 |
| Eccentric grazing, inclination triplets | 240 | 30 | 30 | 100 | 300 |

Broad hot-detached training reached its ceiling of 960 native attempts with 141 complete atmosphere pairs, leaving 38 curve slots unfilled. The native atmosphere check refused 641 attempts. In 546 cases it named the cool secondary and in 95 it named the TMAP primary. [Attempt limits and realized counts](reports/quotas.csv) · [Every geometry, atmosphere, passband and split](reports/coverage.csv)

## Realized physical coverage

Ranges below use usable native records across all partitions. Every new curve uses Johnson V. All secondary atmospheres are CK2004. The paired primaries use blackbody and TMAP sdO. [All parameter extrema by coverage cell](reports/parameter-extrema.csv) · [Proposals and replacements](manifests/frozen-parameters.csv.gz)

| Region | Period (days) | q | Primary temperature (K) | Secondary temperature (K) | Inclination (deg) |
|---|---:|---:|---:|---:|---:|
| Ordinary detached | 0.250–98.621 | 0.141–1.495 | 3,528–43,863 | 3,505–29,028 | 4.32–89.95 |
| Contact | 0.201–62.121 | 0.140–1.498 | 3,608–24,669 | 3,547–27,053 | 1.73–89.55 |
| Semi-detached, primary donor | 0.244–34.447 | 0.140–1.473 | 3,579–24,918 | 3,519–28,768 | 5.75–89.99 |
| Semi-detached, secondary donor | 0.255–34.931 | 0.141–1.499 | 3,518–24,197 | 3,539–27,264 | 5.58–89.91 |
| Hot detached, paired | 0.124–0.637 | 0.171–1.149 | 40,571–139,818 | 3,520–8,785 | 5.04–89.74 |
| M 3-1 to existing hot coverage, paired | 0.122–0.263 | 0.170–0.564 | 44,749–80,708 | 3,587–8,775 | 54.14–85.20 |
| Eccentric grazing, inclination triplets | 1.298–21.689 | 0.146–1.457 | 3,913–19,307 | 3,629–20,255 | 74.78–86.60 |

## Native outcomes

The dispatcher recorded 4,420 native attempts and 2,610 successful light curves. The frozen group criteria assigned 48 successes to supplementary shards. PHOEBE refused 1,737 attempts at the atmosphere-coverage check and 73 at surface meshing. The frozen plan recorded 12,018 rejected Sobol draws, including split routing. [Refused parameters](manifests/refused-parameters.csv.gz) · [Failure counts by stratum](reports/refusals.csv) · [Component named by each atmosphere refusal](reports/atmosphere-limit-components.csv) · [Pre-dispatch draw log](expansion/plan/rejected-draws.jsonl.gz)

Across usable grazing triplets, the primary eclipse disappeared outside in 55 groups and the secondary in 45 groups. Each inside member showed both events. All 48 supplementary successes were blackbody curves whose TMAP partners were refused, comprising 43 broad hot-detached and five M 3-1 curves. [Group-level outcomes](reports/group-outcomes.csv)

The separate low-q diagnostic made 30 attempts at q 0.12215–0.22478 and fill-out 0.02361–0.09928. PHOEBE refused all 30 during surface meshing. The diagnostic budget was separate from the broad and targeted quotas.

## Replay and computation

The four hosts reproduced all eight v1.1.0 reference cases. Each 512-phase reference matched the archived native and normalized flux hashes. Somerville used its qualified Haswell OpenBLAS kernel and NumPy CPU profile. The 120-curve targeted pilot comprised 30 M 3-1 pairs and 20 verified grazing triplets. The whole native run took 17.2 minutes from first lease to final receipt. [Host reference results](expansion/parity/summary.json) · [Pilot parameters](manifests/pilot-parameters.csv.gz) · [Host capacity history](reports/host-capacity.jsonl.gz)

| Host | Usable curves | Native attempts | Wall minutes | Peak worker MiB | Maximum concurrent groups |
|---|---:|---:|---:|---:|---:|
| Cabbage | 556 | 972 | 16.99 | 259.5 | 14 |
| Ada | 599 | 1,051 | 17.22 | 249.0 | 15 |
| Boole | 616 | 1,026 | 17.05 | 254.2 | 15 |
| Somerville | 791 | 1,371 | 16.75 | 255.9 | 15 |

Ada independently replayed eight training cases generated on other hosts. All eight matched bit for bit in both native and normalized flux. One independent replay launcher invocation stopped while loading a table directory, before native compute. The corrected invocation completed on Ada. Every successful output has 512 distinct phases and 257 separate one-sided complex FFT coefficients. The maximum full-spectrum reconstruction error was 1.44e-15. [Independent replays](reports/independent-replays.json) · [Replay launcher log](reports/replay-infrastructure.json) · [Numerical verification](reports/verification.json)

The independent exclusion check compared every new frozen candidate to all 52,660 v1.1.0 records. The minimum realized distance to the archive was 1.0026, and the minimum between new partitions was 1.0052, with a required minimum greater than 1. Sealed native flux and FFT outputs are stored by partition. [Frozen metric and seeds](expansion/plan/freeze.json) · [Split manifest](manifests/splits.json) · [File checksums](SHA256SUMS)
