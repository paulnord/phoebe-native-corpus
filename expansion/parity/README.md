# Cross-host native reference

Every host computed the same detached reference using PHOEBE 2.5.4, identical driver and table hashes, identical physical settings, and 512 equally spaced phases starting at −0.5. The preregistered limits were 1e−8 maximum and 1e−9 RMS in median-normalized flux. The historical comparison also checked the 128 shared, distinct phase samples of the original rounded reference after normalizing on those same samples.

Cabbage, Ada and Boole have Ryzen 9 5950X processors. The initial run on the Ryzen 9 9950X in Somerville differed from Cabbage by 6.16336e−4 maximum and 2.36310e−4 RMS. Its default profile was quarantined. All four ran the same compiled PHOEBE extension and used binary64 values. On this machine the same OpenBLAS library detected a different numerical kernel.

| Somerville reference profile | Maximum normalized-flux difference from Cabbage |
|---|---:|
| Native selection on repeat | 6.16336e−4 |
| Match NumPy's AVX dispatch alone | 6.16336e−4 |
| Force the Haswell OpenBLAS kernel | 2.22045e−16 |
| Match both libraries | 0 |

The qualified Somerville worker pins `OPENBLAS_CORETYPE=Haswell` and disables NumPy's AVX-512 dispatch levels. The official repeat matched both Cabbage flux hashes. An independent contact replay and a hot TMAP replay also matched the archived curves exactly. The original discrepant reference appears only in the parity diagnostics. The four-profile experiment identifies the library dispatch responsible for the reference difference. The internal PHOEBE step that amplified the roundoff remains untraced.

OpenBLAS names these implementations after CPU families. Haswell uses AVX2 and Skylake-X can use AVX-512. The vector instruction width and the precision of each number are separate properties. [OpenBLAS CPU support](https://github.com/OpenMathLib/OpenBLAS#supported-cpus-and-operating-systems)

[Accepted host profiles](summary.json) · [Initial profiles](original-summary.json) · [Controlled comparison](somerville/diagnosis/comparison.json)
