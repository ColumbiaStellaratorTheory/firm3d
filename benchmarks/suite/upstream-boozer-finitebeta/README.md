# Benchmark: upstream's Boozer finite-beta example

[← All benchmarks](../../README.md)

The workload of upstream firm3d's
`examples/gpu_boozer_finitebeta_tracing`, one of the seven examples
upstream's GPU CI runs as a regression test
(`.github/scripts/run_gpu_tests.sh`): fusion-birth alphas in the ARIES-CS
equilibrium (`boozmn_ariescs_low_res.nc`) at finite beta, a 15³ table,
tolerance 1e-6, 10 ms, seeded sampling (seed 1). The vacuum field is not
enforced (`enforce_vacuum: false`), so both backends integrate the full
guiding-centre equations, K included: the CPU's `gc` mode and Metal's
finite-beta kernel. Otherwise the workload is that of
[upstream's Boozer vacuum example](../upstream-boozer-vacuum/README.md).

As in the example, the GPU table is built from the radial interpolant
(`gpu_table_from: radial_interpolant` in `config.yaml`),
while the CPU traces the 15³ interpolated field, so the two backends see
slightly different tables of one field.

Upstream traces 100,000 alphas; this benchmark traces up to 10,000, which
keeps the CPU leg to minutes. The sampling is upstream's, and an ensemble
of n alphas is the first n of upstream's 100,000: their start positions
are bitwise those of upstream's run, and their parallel speeds agree to
the last bit.

## Results

<!-- make_plots:summary -->
| Machine | Runs | CPU ranks | 5,000 × 10 ms: CPU / GPU | Speedup | 10,000 × 10 ms: CPU / GPU | Speedup | Lost, CPU / GPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 2 | 10 | 291.5 s / 6.1 s | 47.9× | 572.7 s / 11.5 s | 49.8× | 1071 / 1080 |

Timings are each machine's medians over its runs of this benchmark (Runs), each of which
times the GPU's ensembles 3 times, and the CPU's of up to 1,000 particles. A timing
taken while other processes left its leg less than 90% of the cores it uses (the CPU
leg's ranks, one for the GPU leg's host thread), or while the Mac was warm, is left out
of a median when the machine has a timing without either; † marks a median of such
timings alone, drawn hollow in the plots, where bars span a timing's repeats and runs.
Repeats of the same CPU work on an M4 MacBook Pro in use varied by up to 20%
(2026-12-03), so smaller differences between two timings are within the noise.
<!-- /make_plots:summary -->

![Wall time vs ensemble size](plots/scaling.png)

*Scaling leg: wall time against ensemble size (log–log), and the speedup.*

![Loss fraction vs time](plots/validation.png)

*Validation leg: cumulative loss fraction of 10,000 alphas over 10 ms.*

![Metal GPU wall time by machine](plots/gpu_machines.png)

*GPU wall time alone, one line per machine.*

## Physics agreement, marker by marker

<!-- make_plots:physics -->
| Machine | CPU vs GPU | Reference GPU vs GPU | Reference CPU vs CPU |
| --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 745 fates differ (368 / 377), p 0.77; losses +1% (95% CI -4% to +6%); loss time ×1.003, p 0.53 | reference | reference |
<!-- /make_plots:physics -->

The comparisons are those described on the
[first benchmark's page](../alpha-loss-wistell-a/README.md#physics-agreement-marker-by-marker).
Expect far more markers whose fate differs than in Wistell-A: about 11% of
these alphas are lost in 10 ms, and at that length their orbits are
chaotic, so roundoff decides many fates. Upstream's own run shows the
scale: on one A100, its double- and single-precision traces of the same
100,000 alphas end differently for 7,324 of them, split almost evenly
(3,692 / 3,632). What matters is whether the split stays even.

## Markers at tmax

<!-- make_plots:survivors -->
| Machine | Traces | Paired | s | pitch | energy error |
| --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | CPU vs GPU | 8,552 | shift -3.4e-04 (-2.0e-03 to +1.4e-03); spread ×1.001; KS D 0.007, p 0.97; AD p ≥ 0.25 | shift +5.3e-04 (-1.4e-03 to +2.4e-03); spread ×1.002; KS D 0.005, p 1; AD p ≥ 0.25 | median abs 3.4e-03 (CPU) / 3.2e-03 (GPU); shift +9.8e-04 (+7.6e-04 to +1.2e-03) |
<!-- /make_plots:survivors -->

![Radial label, pitch, and energy error at tmax](plots/survivors.png)

*Markers confined at tmax on both backends: flux label, pitch, and energy error, CPU against GPU.*

The markers both backends keep to tmax are compared as described on the
[first benchmark's page](../alpha-loss-wistell-a/README.md#markers-at-tmax).

## Upstream's CUDA run, for reference

One run of the example on NERSC Perlmutter (NVIDIA A100 80 GB,
`FIRM3D_GPU_BENCHMARK=1`, firm3d branch `full-orbit` at `15b55288`):

| 100,000 alphas × 10 ms | Lost | Tracing time |
| --- | --- | --- |
| CUDA, double | 10.918% | 31.4 s |
| CUDA, single | 10.858% | 18.4 s |

The ensemble is ten times this benchmark's largest, so compare loss
fractions, not counts, and expect this benchmark's to scatter about
upstream's by roughly ±0.6 percentage points (95%).

### Particle by particle

This benchmark's alphas are the first of upstream's, so each machine's
traces can be set against upstream's own, marker by marker, with the
comparisons of the table above. Every pair of codes, including the two
double-precision ones, disagrees on some fates: at 10 ms roundoff decides
them. The line below the table gives upstream's own double-against-single
disagreement, the scale to read the others against.

<!-- make_plots:reference -->
| Machine | CUDA double vs CPU | CUDA double vs GPU | CUDA single vs GPU |
| --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 759 fates differ (400 / 359), p 0.15; losses -4% (95% CI -8% to +1%); loss time ×0.997, p 0.91 | 728 fates differ (380 / 348), p 0.25; losses -3% (95% CI -8% to +2%); loss time ×1.000, p 0.54 | 727 fates differ (369 / 358), p 0.71; losses -1% (95% CI -6% to +4%); loss time ×1.000, p 0.57 |

CUDA double vs CUDA single, the same 10,000 particles: 769 fates differ (395
/ 374), p 0.47; losses -2% (95% CI -7% to +3%); loss time ×0.999, p 0.081.

Reference: the first 10,000 particles of
`gpu_boozer_finitebeta_tracing_particle_data.csv` (sha256 `b183ebc68e74`),
upstream firm3d's GPU examples on NERSC Perlmutter (NVIDIA A100 80 GB,
FIRM3D_GPU_BENCHMARK=1, 100,000 alphas), firm3d branch full-orbit at
15b55288, each traced in double and in single precision (collisional
examples in double only).
<!-- /make_plots:reference -->

Upstream's data are not in this repository, so only the maintainer can
regenerate this comparison; `references/perlmutter-a100.yaml` says
which run it is.
