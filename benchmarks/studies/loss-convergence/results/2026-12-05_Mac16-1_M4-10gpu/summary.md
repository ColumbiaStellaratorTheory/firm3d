# Loss-convergence study: CPU-vs-Metal loss differences split by error source

## wistell-a (5,000 markers, 0.01 s)

| Run | Backend | Field | Cells | tol | Lost | Loss fraction (95% CI) | Trace |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gpu-24 | Metal float32 | table of exact field | 24 | 1e-6 | 43 | 0.86% (0.62% to 1.16%) | 8 s |
| gpu-32 | Metal float32 | table of exact field | 32 | 1e-6 | 44 | 0.88% (0.64% to 1.18%) | 10 s |
| gpu-48 | Metal float32 | table of exact field | 48 | 1e-6 | 48 | 0.96% (0.71% to 1.27%) | 11 s |
| gpu-64 | Metal float32 | table of exact field | 64 | 1e-6 | 44 | 0.88% (0.64% to 1.18%) | 13 s |
| gpu-80 | Metal float32 | table of exact field | 80 | 1e-6 | 43 | 0.86% (0.62% to 1.16%) | 14 s |
| gpu-48-suite | Metal float32 | table of CPU interpolant | 48 | 1e-6 | 48 | 0.96% (0.71% to 1.27%) | 12 s |
| gpu-48-tol1e-7 | Metal float32 | table of exact field | 48 | 1e-7 | 39 | 0.78% (0.56% to 1.06%) | 17 s |
| gpu-48-nudged | Metal float32 | table of exact field, starts nudged 2.4e-07 | 48 | 1e-6 | 45 | 0.90% (0.66% to 1.20%) | 11 s |
| cpu-48 | CPU float64 | CPU interpolant | 48 | 1e-6 | 43 | 0.86% (0.62% to 1.16%) | 152 s |
| cpu-64 | CPU float64 | CPU interpolant | 64 | 1e-6 | 43 | 0.86% (0.62% to 1.16%) | 232 s |
| cpu-48-tol1e-8 | CPU float64 | CPU interpolant | 48 | 1e-8 | 42 | 0.84% (0.61% to 1.13%) | 332 s |

| Isolates | a → b | Fates differ (a only / b only) | McNemar p | Losses, b vs a (95% CI) |
| --- | --- | --- | --- | --- |
| floor: starts nudged by float32 roundoff | gpu-48 → gpu-48-nudged | 3 (3 / 0) | 0.25 | -6.2% (-14.0% to +0.0%) |
| (b) GPU table 24 vs 80 | gpu-80 → gpu-24 | 6 (3 / 3) | 1 | +0.0% (-10.9% to +12.2%) |
| (b) GPU table 32 vs 80 | gpu-80 → gpu-32 | 9 (4 / 5) | 1 | +2.3% (-10.9% to +17.9%) |
| (b) GPU table 48 vs 80 | gpu-80 → gpu-48 | 9 (2 / 7) | 0.18 | +11.6% (-2.0% to +28.6%) |
| (b) GPU table 64 vs 80 | gpu-80 → gpu-64 | 9 (4 / 5) | 1 | +2.3% (-10.9% to +17.9%) |
| table from CPU interpolant vs exact field | gpu-48 → gpu-48-suite | 0 (0 / 0) | 1 | +0.0% (-7.7% to +7.7%) |
| (a) CPU interpolant 48 vs 64 | cpu-64 → cpu-48 | 10 (5 / 5) | 1 | +0.0% (-14.0% to +15.8%) |
| (d) GPU tol 1e-7 vs 1e-6 | gpu-48 → gpu-48-tol1e-7 | 11 (10 / 1) | 0.012 | -18.8% (-31.6% to -6.7%) |
| (d) CPU tol 1e-6 vs 1e-8 | cpu-48-tol1e-8 → cpu-48 | 11 (5 / 6) | 1 | +2.4% (-12.5% to +20.0%) |
| suite: GPU vs CPU, 48, tol 1e-6 | cpu-48 → gpu-48-suite | 7 (1 / 6) | 0.12 | +11.6% (+0.0% to +27.0%) |
| (c) GPU float32 vs CPU float64, 48, tol 1e-6 | cpu-48 → gpu-48 | 7 (1 / 6) | 0.12 | +11.6% (+0.0% to +27.0%) |
| (c) GPU float32 vs CPU float64, 64, tol 1e-6 | cpu-64 → gpu-64 | 9 (4 / 5) | 1 | +2.3% (-10.9% to +17.9%) |
| GPU tol 1e-7 vs CPU tol 1e-8, 48 | cpu-48-tol1e-8 → gpu-48-tol1e-7 | 9 (6 / 3) | 0.51 | -7.1% (-20.8% to +7.1%) |

| Run | Cells | Against | B: max | B: rms | ∇B: max | ∇B: rms |
| --- | --- | --- | --- | --- | --- | --- |
| gpu-24 | 24 | exact field | 1.3e-04 | 8.5e-06 | 1.9e-03 | 1.2e-04 |
| gpu-32 | 32 | exact field | 3.1e-05 | 2.4e-06 | 8.7e-04 | 3.4e-05 |
| gpu-48 | 48 | exact field | 2.0e-05 | 1.2e-06 | 1.5e-04 | 7.5e-06 |
| gpu-48 | 48 | CPU interpolant, same cells | 5.0e-07 | 9.6e-08 | 3.2e-06 | 2.5e-07 |
| gpu-64 | 64 | exact field | 1.6e-06 | 1.5e-07 | 3.8e-05 | 2.1e-06 |
| gpu-80 | 80 | exact field | 4.3e-06 | 2.0e-07 | 2.3e-05 | 1.0e-06 |
| gpu-48-suite | 48 | exact field | 2.0e-05 | 1.2e-06 | 1.5e-04 | 7.5e-06 |
| gpu-48-suite | 48 | CPU interpolant, same cells | 5.0e-07 | 9.6e-08 | 3.2e-06 | 2.5e-07 |
| gpu-48-tol1e-7 | 48 | exact field | 2.0e-05 | 1.2e-06 | 1.5e-04 | 7.5e-06 |
| gpu-48-tol1e-7 | 48 | CPU interpolant, same cells | 5.0e-07 | 9.6e-08 | 3.2e-06 | 2.5e-07 |
| gpu-48-nudged | 48 | exact field | 2.0e-05 | 1.2e-06 | 1.5e-04 | 7.5e-06 |
| gpu-48-nudged | 48 | CPU interpolant, same cells | 5.0e-07 | 9.6e-08 | 3.2e-06 | 2.5e-07 |

## upstream-boozer-vacuum (10,000 markers, 0.01 s)

| Run | Backend | Field | Cells | tol | Lost | Loss fraction (95% CI) | Trace |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gpu-15 | Metal float32 | table of exact field | 15 | 1e-6 | 1033 | 10.33% (9.74% to 10.94%) | 7 s |
| gpu-24 | Metal float32 | table of exact field | 24 | 1e-6 | 1020 | 10.20% (9.61% to 10.81%) | 10 s |
| gpu-32 | Metal float32 | table of exact field | 32 | 1e-6 | 1071 | 10.71% (10.11% to 11.33%) | 13 s |
| gpu-48 | Metal float32 | table of exact field | 48 | 1e-6 | 1049 | 10.49% (9.90% to 11.11%) | 16 s |
| gpu-64 | Metal float32 | table of exact field | 64 | 1e-6 | 1045 | 10.45% (9.86% to 11.07%) | 18 s |
| gpu-15-tol1e-7 | Metal float32 | table of exact field | 15 | 1e-7 | 1051 | 10.51% (9.92% to 11.13%) | 13 s |
| gpu-15-nudged | Metal float32 | table of exact field, starts nudged 2.4e-07 | 15 | 1e-6 | 1002 | 10.02% (9.44% to 10.63%) | 7 s |
| cpu-15 | CPU float64 | CPU interpolant | 15 | 1e-6 | 1036 | 10.36% (9.77% to 10.97%) | 220 s |
| cpu-48 | CPU float64 | CPU interpolant | 48 | 1e-6 | 1052 | 10.52% (9.93% to 11.14%) | 236 s |

| Isolates | a → b | Fates differ (a only / b only) | McNemar p | Losses, b vs a (95% CI) |
| --- | --- | --- | --- | --- |
| floor: starts nudged by float32 roundoff | gpu-15 → gpu-15-nudged | 715 (373 / 342) | 0.26 | -3.0% (-7.9% to +2.1%) |
| (b) GPU table 15 vs 64 | gpu-64 → gpu-15 | 726 (369 / 357) | 0.68 | -1.1% (-6.0% to +4.0%) |
| (b) GPU table 24 vs 64 | gpu-64 → gpu-24 | 701 (363 / 338) | 0.36 | -2.4% (-7.3% to +2.7%) |
| (b) GPU table 32 vs 64 | gpu-64 → gpu-32 | 732 (353 / 379) | 0.36 | +2.5% (-2.6% to +7.8%) |
| (b) GPU table 48 vs 64 | gpu-64 → gpu-48 | 724 (360 / 364) | 0.91 | +0.4% (-4.6% to +5.6%) |
| (a) CPU interpolant 15 vs 48 | cpu-48 → cpu-15 | 756 (386 / 370) | 0.59 | -1.5% (-6.5% to +3.7%) |
| (d) GPU tol 1e-7 vs 1e-6 | gpu-15 → gpu-15-tol1e-7 | 778 (380 / 398) | 0.54 | +1.7% (-3.6% to +7.2%) |
| suite: GPU vs CPU, 15, tol 1e-6 | cpu-15 → gpu-15 | 725 (364 / 361) | 0.94 | -0.3% (-5.3% to +5.0%) |
| (c) GPU float32 vs CPU float64, 48, tol 1e-6 | cpu-48 → gpu-48 | 723 (363 / 360) | 0.94 | -0.3% (-5.2% to +4.9%) |

| Run | Cells | Against | B: max | B: rms | ∇B: max | ∇B: rms |
| --- | --- | --- | --- | --- | --- | --- |
| gpu-15 | 15 | exact field | 3.1e-04 | 2.4e-05 | 5.0e-03 | 3.9e-04 |
| gpu-15 | 15 | CPU interpolant, same cells | 4.4e-07 | 8.6e-08 | 3.0e-06 | 2.2e-07 |
| gpu-24 | 24 | exact field | 5.8e-05 | 3.3e-06 | 1.7e-03 | 1.2e-04 |
| gpu-32 | 32 | exact field | 1.7e-05 | 9.3e-07 | 3.8e-04 | 2.4e-05 |
| gpu-48 | 48 | exact field | 9.3e-06 | 6.1e-07 | 8.7e-05 | 5.7e-06 |
| gpu-64 | 64 | exact field | 2.2e-06 | 1.1e-07 | 5.7e-05 | 2.2e-06 |
| gpu-15-tol1e-7 | 15 | exact field | 3.1e-04 | 2.4e-05 | 5.0e-03 | 3.9e-04 |
| gpu-15-tol1e-7 | 15 | CPU interpolant, same cells | 4.4e-07 | 8.6e-08 | 3.0e-06 | 2.2e-07 |
| gpu-15-nudged | 15 | exact field | 3.1e-04 | 2.4e-05 | 5.0e-03 | 3.9e-04 |
| gpu-15-nudged | 15 | CPU interpolant, same cells | 4.4e-07 | 8.6e-08 | 3.0e-06 | 2.2e-07 |

## wistell-a-50k (50,000 markers, 0.01 s)

| Run | Backend | Field | Cells | tol | Lost | Loss fraction (95% CI) | Trace |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gpu-24 | Metal float32 | table of exact field | 24 | 1e-6 | 634 | 1.27% (1.17% to 1.37%) | 63 s |
| gpu-48 | Metal float32 | table of exact field | 48 | 1e-6 | 631 | 1.26% (1.17% to 1.36%) | 101 s |
| gpu-80 | Metal float32 | table of exact field | 80 | 1e-6 | 623 | 1.25% (1.15% to 1.35%) | 125 s |
| gpu-48-tol1e-7 | Metal float32 | table of exact field | 48 | 1e-7 | 626 | 1.25% (1.16% to 1.35%) | 143 s |
| gpu-48-nudged | Metal float32 | table of exact field, starts nudged 2.4e-07 | 48 | 1e-6 | 642 | 1.28% (1.19% to 1.39%) | 101 s |
| gpu-48-nudged-down | Metal float32 | table of exact field, starts nudged -2.4e-07 | 48 | 1e-6 | 634 | 1.27% (1.17% to 1.37%) | 101 s |

| Isolates | a → b | Fates differ (a only / b only) | McNemar p | Losses, b vs a (95% CI) |
| --- | --- | --- | --- | --- |
| floor: starts nudged up by float32 roundoff | gpu-48 → gpu-48-nudged | 75 (32 / 43) | 0.25 | +1.7% (-0.9% to +4.5%) |
| floor: starts nudged down by float32 roundoff | gpu-48 → gpu-48-nudged-down | 89 (43 / 46) | 0.83 | +0.5% (-2.4% to +3.5%) |
| (b) GPU table 24 vs 80 | gpu-80 → gpu-24 | 99 (44 / 55) | 0.31 | +1.8% (-1.3% to +5.0%) |
| (b) GPU table 48 vs 80 | gpu-80 → gpu-48 | 94 (43 / 51) | 0.47 | +1.3% (-1.8% to +4.4%) |
| (d) GPU tol 1e-7 vs 1e-6 | gpu-48 → gpu-48-tol1e-7 | 107 (56 / 51) | 0.7 | -0.8% (-4.0% to +2.5%) |

| Run | Cells | Against | B: max | B: rms | ∇B: max | ∇B: rms |
| --- | --- | --- | --- | --- | --- | --- |
| gpu-24 | 24 | exact field | 1.3e-04 | 8.5e-06 | 1.9e-03 | 1.2e-04 |
| gpu-48 | 48 | exact field | 2.0e-05 | 1.2e-06 | 1.5e-04 | 7.5e-06 |
| gpu-48 | 48 | CPU interpolant, same cells | 5.0e-07 | 9.6e-08 | 3.2e-06 | 2.5e-07 |
| gpu-80 | 80 | exact field | 4.3e-06 | 2.0e-07 | 2.3e-05 | 1.0e-06 |
| gpu-48-tol1e-7 | 48 | exact field | 2.0e-05 | 1.2e-06 | 1.5e-04 | 7.5e-06 |
| gpu-48-tol1e-7 | 48 | CPU interpolant, same cells | 5.0e-07 | 9.6e-08 | 3.2e-06 | 2.5e-07 |
| gpu-48-nudged | 48 | exact field | 2.0e-05 | 1.2e-06 | 1.5e-04 | 7.5e-06 |
| gpu-48-nudged | 48 | CPU interpolant, same cells | 5.0e-07 | 9.6e-08 | 3.2e-06 | 2.5e-07 |
| gpu-48-nudged-down | 48 | exact field | 2.0e-05 | 1.2e-06 | 1.5e-04 | 7.5e-06 |
| gpu-48-nudged-down | 48 | CPU interpolant, same cells | 5.0e-07 | 9.6e-08 | 3.2e-06 | 2.5e-07 |
