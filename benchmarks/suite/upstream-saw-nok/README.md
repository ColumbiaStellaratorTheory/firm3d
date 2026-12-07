# Benchmark: upstream's shear-Alfven-wave no-K example

[← All benchmarks](../../README.md)

The workload of upstream firm3d's `examples/gpu_saw_nok_tracing`, one of the seven
examples upstream's GPU CI runs as a regression test
(`.github/scripts/run_gpu_tests.sh`): fusion-birth alphas in the ARIES-CS field
(`boozmn_ariescs_low_res.nc`) without K (`no_K: true`: finite beta, K
dropped, so both tracers integrate the no-K equations) under shear Alfven
waves,
a 15³ table, tolerance 1e-6, 10 ms. The waves are upstream's AE3D eigenmode
(`examples/tracing_with_AE/ae.npy`: five harmonics at 51,000 rad/s, peak
normal perturbation 5e-3 of B0), as the example builds them, and they do
work on the alphas: both tracers therefore take each alpha's magnetic
moment at its birth, from the 3.52 MeV birth speed, and the energy is free
to change. The GPU tabulates the waves' equilibrium, the 15³ interpolated
field the CPU traces.

Upstream traces 100,000 alphas; this benchmark traces up to 10,000, which
keeps the CPU leg affordable. The sampling is the example's: numpy's global
generator seeded once (1800), all 100,000 positions drawn, then all parallel
speeds, so every ensemble draws the whole population and keeps its first n.
They are upstream's own first n: start positions bitwise those of upstream's
run, parallel speeds to the last bit.

The CPU baseline is upstream firm3d's tracer as it stands: profiling
found about 40–50% of a CPU rank's time in allocating temporary arrays
inside its field evaluation
([profiling report](../../../docs/metal/profiling-2026-12.md)). Against a
CPU path without that overhead the speedup would be smaller, by an
estimate not yet measured: roughly 40–50% of the figures below.

## Results

<!-- make_plots:summary -->
| Machine | Runs | CPU ranks | 5,000 × 10 ms: CPU / GPU | Speedup | 10,000 × 10 ms: CPU / GPU | Speedup | Lost, CPU / GPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 2 | 10 | 501.4 s / 6.7 s | 75.4× | 1016.1 s / 11.0 s | 92.5× | 1728 / 1631 |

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
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 987 fates differ (542 / 445), p 0.0022; losses -6% (95% CI -9% to -2%); loss time ×1.003, p 0.57 | reference | reference |
<!-- /make_plots:physics -->

The comparisons are those described on the
[first benchmark's page](../alpha-loss-wistell-a/README.md#physics-agreement-marker-by-marker).
About 17% of these alphas are lost in 10 ms, and at that length their
orbits are chaotic, so roundoff decides many fates. Upstream's own run shows
the scale: on one A100, its double- and single-precision traces of the same
100,000 alphas end differently for 9,987 of them, split almost evenly
(5,018 / 4,969). What matters is whether the split stays even.

On the M4 the split is not even in the runs of 2026-12-06 and 2026-12-07
(whose traces are bitwise the same on both backends): the GPU loses 6%
fewer alphas than the CPU. The CPU's trace is bitwise that of the run of
2026-12-05, which found -1% (95% CI -5% to +2%); the GPU kernel changed in
between (compensated state, regrouped particles), and with its float32
rounding the fates of about 1,000 alphas. Against upstream's CUDA double
trace of the same alphas (table below) the CPU loses 4% more and the GPU 2%
fewer, on either side of it: the CPU-vs-GPU change is the two scatters
added, not the GPU moving away from CUDA. A fresh sample bears this out:
20,000 other alphas (this config with seed 1801, traced once on the same
M4 and code on 2026-12-06) give +1% (95% CI -1% to +4%; 961 / 999 fates
differ, p 0.4): the [fresh-sample study](../../studies/saw-nok-fresh-sample/README.md).

## Markers at tmax

<!-- make_plots:survivors -->
| Machine | Traces | Paired | s | pitch | energy error |
| --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | CPU vs GPU | 7,827 | shift +3.2e-04 (-1.4e-03 to +2.0e-03); spread ×0.994; KS D 0.007, p 0.98; AD p ≥ 0.25 | shift +1.1e-03 (-8.1e-04 to +3.0e-03); spread ×1.001; KS D 0.006, p 1; AD p ≥ 0.25 | not conserved (waves) |
<!-- /make_plots:survivors -->

![Radial label, pitch, and energy error at tmax](plots/survivors.png)

*Markers confined at tmax on both backends: flux label and pitch, CPU against GPU.*

The markers both backends keep to tmax are compared as described on the
[first benchmark's page](../alpha-loss-wistell-a/README.md#markers-at-tmax).
The waves exchange energy with the markers, so the energy error is not
compared.

## Upstream's CUDA run, for reference

One run of the example on NERSC Perlmutter (NVIDIA A100 80 GB,
`FIRM3D_GPU_BENCHMARK=1`, firm3d branch `full-orbit` at `15b55288`):

| 100,000 alphas × 10 ms | Lost | Tracing time |
| --- | --- | --- |
| CUDA, double | 16.740% | 40.7 s |
| CUDA, single | 16.691% | 27.8 s |

The ensemble is ten times this benchmark's largest, so compare loss
fractions, not counts, and expect this benchmark's to scatter about
upstream's by roughly ±0.7 percentage points (95%).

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
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 978 fates differ (457 / 521), p 0.044; losses +4% (95% CI +0% to +8%); loss time ×0.998, p 0.16 | 1019 fates differ (526 / 493), p 0.32; losses -2% (95% CI -6% to +2%); loss time ×1.000, p 0.27 | 1015 fates differ (518 / 497), p 0.53; losses -1% (95% CI -5% to +3%); loss time ×1.000, p 0.76 |

CUDA double vs CUDA single, the same 10,000 particles: 972 fates differ (492
/ 480), p 0.72; losses -1% (95% CI -4% to +3%); loss time ×1.001, p 0.12.

Reference: the first 10,000 particles of
`gpu_saw_nok_tracing_particle_data.csv` (sha256 `58d6424fa3d5`), upstream
firm3d's GPU examples on NERSC Perlmutter (NVIDIA A100 80 GB,
FIRM3D_GPU_BENCHMARK=1, 100,000 alphas), firm3d branch full-orbit at
15b55288, each traced in double and in single precision (collisional
examples in double only).
<!-- /make_plots:reference -->

Upstream's data are not in this repository, so only the maintainer can
regenerate this comparison; `references/perlmutter-a100.yaml` says
which run it is.
