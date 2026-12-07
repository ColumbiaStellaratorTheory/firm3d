# Benchmark: upstream's shear-Alfven-wave example

[← All benchmarks](../../README.md)

The workload of upstream firm3d's `examples/gpu_saw_tracing`, one of the seven
examples upstream's GPU CI runs as a regression test
(`.github/scripts/run_gpu_tests.sh`): fusion-birth alphas in the ATEN vacuum field
(`boozmn_aten_rescaled.nc`) under shear Alfven waves,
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
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 1 | 10 | 525.5 s / 8.0 s | 65.3× | 1053.9 s / 14.1 s | 74.6× | 1220 / 1231 |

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
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 921 fates differ (455 / 466), p 0.74; losses +1% (95% CI -4% to +6%); loss time ×1.001, p 0.13 | reference | reference |
<!-- /make_plots:physics -->

The comparisons are those described on the
[first benchmark's page](../alpha-loss-wistell-a/README.md#physics-agreement-marker-by-marker).
About 12% of these alphas are lost in 10 ms, and at that length their
orbits are chaotic, so roundoff decides many fates. Upstream's own run shows
the scale: on one A100, its double- and single-precision traces of the same
100,000 alphas end differently for 8,730 of them, split almost evenly
(4,369 / 4,361). What matters is whether the split stays even.

## Markers at tmax

<!-- make_plots:survivors -->
| Machine | Traces | Paired | s | pitch | energy error |
| --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | CPU vs GPU | 8,314 | shift +1.4e-05 (-2.4e-03 to +2.5e-03); spread ×0.995; KS D 0.014, p 0.39; AD p ≥ 0.25 | shift -2.9e-03 (-6.6e-03 to +8.8e-04); spread ×1.001; KS D 0.009, p 0.9; AD p ≥ 0.25 | not conserved (waves) |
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
| CUDA, double | 11.866% | 60.4 s |
| CUDA, single | 11.858% | 41.4 s |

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
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 928 fates differ (464 / 464), p 1; losses +0% (95% CI -5% to +5%); loss time ×1.000, p 0.48 | 941 fates differ (465 / 476), p 0.74; losses +1% (95% CI -4% to +6%); loss time ×1.001, p 0.00095 | 874 fates differ (435 / 439), p 0.92; losses +0% (95% CI -4% to +5%); loss time ×1.000, p 0.18 |

CUDA double vs CUDA single, the same 10,000 particles: 919 fates differ (456
/ 463), p 0.84; losses +1% (95% CI -4% to +6%); loss time ×1.000, p 0.017.

Reference: the first 10,000 particles of `gpu_saw_tracing_particle_data.csv`
(sha256 `54fd1ee34406`), upstream firm3d's GPU examples on NERSC Perlmutter
(NVIDIA A100 80 GB, FIRM3D_GPU_BENCHMARK=1, 100,000 alphas), firm3d branch
full-orbit at 15b55288, each traced in double and in single precision
(collisional examples in double only).
<!-- /make_plots:reference -->

Upstream's data are not in this repository, so only the maintainer can
regenerate this comparison; `references/perlmutter-a100.yaml` says
which run it is.
