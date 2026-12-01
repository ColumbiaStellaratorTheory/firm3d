# Benchmark: upstream's shear-Alfven-wave no-K example

[← All benchmarks](README.md)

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

## Results

<!-- make_plots:summary -->
| Machine | CPU ranks | 5,000 × 10 ms: CPU / GPU | Speedup | 10,000 × 10 ms: CPU / GPU | Speedup | Lost, CPU / GPU |
| --- | --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 10 | 535.7 s / 12.6 s | 42.6× | 1088.0 s / 22.8 s | 47.7× | 1728 / 1639 |
<!-- /make_plots:summary -->

![Wall time vs ensemble size](plots/upstream-saw-nok/scaling.png)

*Scaling leg: wall time against ensemble size (log–log), and the speedup.*

![Loss fraction vs time](plots/upstream-saw-nok/validation.png)

*Validation leg: cumulative loss fraction of 10,000 alphas over 10 ms.*

![Metal GPU wall time by machine](plots/upstream-saw-nok/gpu_machines.png)

*GPU wall time alone, one line per machine.*

## Physics agreement, marker by marker

<!-- make_plots:physics -->
| Machine | CPU vs GPU | Reference GPU vs GPU | Reference CPU vs CPU |
| --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 923 fates differ (506 / 417), p 0.0037; losses -5% (95% CI -9% to -2%); loss time ×1.002, p 0.98 | reference | reference |
<!-- /make_plots:physics -->

The comparisons are those described on the
[first benchmark's page](alpha-loss-wistell-a.md#physics-agreement-marker-by-marker).
About 17% of these alphas are lost in 10 ms, and at that length their
orbits are chaotic, so roundoff decides many fates. Upstream's own run shows
the scale: on one A100, its double- and single-precision traces of the same
100,000 alphas end differently for 9,987 of them, split almost evenly
(5,018 / 4,969). What matters is whether the split stays even.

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
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 978 fates differ (457 / 521), p 0.044; losses +4% (95% CI +0% to +8%); loss time ×0.998, p 0.16 | 959 fates differ (492 / 467), p 0.44; losses -2% (95% CI -5% to +2%); loss time ×1.002, p 0.013 | 963 fates differ (488 / 475), p 0.7; losses -1% (95% CI -5% to +3%); loss time ×1.001, p 0.063 |

CUDA double vs CUDA single, the same 10,000 particles: 972 fates differ (492
/ 480), p 0.72; losses -1% (95% CI -4% to +3%); loss time ×1.001, p 0.12.

Reference: the first 10,000 particles of
`gpu_saw_nok_tracing_particle_data.csv` (sha256 `58d6424fa3d5`), upstream
firm3d's GPU examples on NERSC Perlmutter (NVIDIA A100 80 GB,
FIRM3D_GPU_BENCHMARK=1, 100,000 alphas), firm3d branch full-orbit at
15b55288, each traced in double and in single precision.
<!-- /make_plots:reference -->

Upstream's data are not in this repository, so only the maintainer can
regenerate this comparison; `references/perlmutter-a100.yaml` says
which run it is.
