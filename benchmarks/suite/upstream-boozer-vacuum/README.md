# Benchmark: upstream's Boozer vacuum example

[← All benchmarks](../../README.md)

The workload of upstream firm3d's `examples/gpu_boozer_vacuum_tracing`, one
of the seven examples upstream's GPU CI runs as a regression test
(`.github/scripts/run_gpu_tests.sh`): fusion-birth alphas in the ARIES-CS
vacuum field (`boozmn_ariescs_low_res.nc`), a 15³ table, tolerance 1e-6,
10 ms, seeded sampling (seed 1). As in the example, the GPU table is built
from the radial interpolant (`gpu_table_from: radial_interpolant` in
`config.yaml`), while the CPU traces the 15³ interpolated
field, so the two backends see slightly different tables of one field.

Upstream traces 100,000 alphas; this benchmark traces up to 10,000, which
keeps the CPU leg to minutes. The sampling is upstream's, and an ensemble
of n alphas is the first n of upstream's 100,000: their start positions
are bitwise those of upstream's run, and their parallel speeds agree to
the last bit.

The CPU baseline is upstream firm3d's tracer as it stands: profiling
found about 40–50% of a CPU rank's time in allocating temporary arrays
inside its field evaluation
([profiling report](../../../docs/metal/profiling-2026-12.md)). Against a
CPU path without that overhead the speedup would be smaller, by an
estimate not yet measured: roughly 50–60% of the figures below.

## Results

<!-- make_plots:summary -->
| Machine | Runs | CPU ranks | 5,000 × 10 ms: CPU / GPU | Speedup | 10,000 × 10 ms: CPU / GPU | Speedup | Lost, CPU / GPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 2 | 10 | 109.9 s / 3.3 s | 32.9× | 219.0 s / 5.9 s | 37.2× | 1036 / 1017 |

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
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 763 fates differ (391 / 372), p 0.51; losses -2% (95% CI -7% to +3%); loss time ×1.002, p 0.51 | reference | reference |
<!-- /make_plots:physics -->

The comparisons are those described on the
[first benchmark's page](../alpha-loss-wistell-a/README.md#physics-agreement-marker-by-marker).
Expect far more markers whose fate differs than in Wistell-A: about 10% of
these alphas are lost in 10 ms, and at that length their orbits are
chaotic, so roundoff decides many fates. Upstream's own run shows the
scale: on one A100, its double- and single-precision traces of the same
100,000 alphas end differently for 7,254 of them, split almost evenly
(3,633 / 3,621). What matters is whether the split stays even.

## Markers at tmax

<!-- make_plots:survivors -->
| Machine | Traces | Paired | s | pitch | energy error |
| --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | CPU vs GPU | 8,592 | shift -9.5e-04 (-2.7e-03 to +7.4e-04); spread ×0.994; KS D 0.006, p 1; AD p ≥ 0.25 | shift +1.1e-03 (-7.8e-04 to +3.0e-03); spread ×1.002; KS D 0.005, p 1; AD p ≥ 0.25 | median abs 3.3e-03 (CPU) / 3.2e-03 (GPU); shift +9.9e-04 (+7.9e-04 to +1.2e-03) |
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
| CUDA, double | 10.434% | 16.5 s |
| CUDA, single | 10.422% | 10.5 s |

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
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 736 fates differ (366 / 370), p 0.91; losses +0% (95% CI -5% to +6%); loss time ×0.998, p 0.43 | 749 fates differ (382 / 367), p 0.61; losses -1% (95% CI -7% to +4%); loss time ×1.001, p 0.26 | 727 fates differ (382 / 345), p 0.18; losses -4% (95% CI -8% to +2%); loss time ×1.000, p 0.94 |

CUDA double vs CUDA single, the same 10,000 particles: 752 fates differ (365
/ 387), p 0.44; losses +2% (95% CI -3% to +8%); loss time ×1.001, p 0.12.

Reference: the first 10,000 particles of
`gpu_boozer_vacuum_tracing_particle_data.csv` (sha256 `6f7b05a00484`),
upstream firm3d's GPU examples on NERSC Perlmutter (NVIDIA A100 80 GB,
FIRM3D_GPU_BENCHMARK=1, 100,000 alphas), firm3d branch full-orbit at
15b55288, each traced in double and in single precision (collisional
examples in double only).
<!-- /make_plots:reference -->

Upstream's data are not in this repository, so only the maintainer can
regenerate this comparison; `references/perlmutter-a100.yaml` says
which run it is.
