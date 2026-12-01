# Benchmark: upstream's Boozer vacuum example

[← All benchmarks](README.md)

The workload of upstream firm3d's `examples/gpu_boozer_vacuum_tracing`, one
of the seven examples upstream's GPU CI runs as a regression test
(`.github/scripts/run_gpu_tests.sh`): fusion-birth alphas in the ARIES-CS
vacuum field (`boozmn_ariescs_low_res.nc`), a 15³ table, tolerance 1e-6,
10 ms, seeded sampling (seed 1). As in the example, the GPU table is built
from the radial interpolant (`gpu_table_from: radial_interpolant` in
`upstream-boozer-vacuum.yaml`), while the CPU traces the 15³ interpolated
field, so the two backends see slightly different tables of one field.

Upstream traces 100,000 alphas; this benchmark traces up to 10,000, which
keeps the CPU leg to minutes. The sampling is upstream's, and an ensemble
of n alphas is the first n of upstream's 100,000: their start positions
are bitwise those of upstream's run, and their parallel speeds agree to
the last bit.

## Results

<!-- make_plots:summary -->
| Machine | CPU ranks | 5,000 × 10 ms: CPU / GPU | Speedup | 10,000 × 10 ms: CPU / GPU | Speedup | Lost, CPU / GPU |
| --- | --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 10 | 137.6 s / 5.8 s | 23.7× | 270.1 s / 10.5 s | 25.7× | 1036 / 1029 |
<!-- /make_plots:summary -->

![Wall time vs ensemble size](plots/upstream-boozer-vacuum/scaling.png)

*Scaling leg: wall time against ensemble size (log–log), and the speedup.*

![Loss fraction vs time](plots/upstream-boozer-vacuum/validation.png)

*Validation leg: cumulative loss fraction of 10,000 alphas over 10 ms.*

![Metal GPU wall time by machine](plots/upstream-boozer-vacuum/gpu_machines.png)

*GPU wall time alone, one line per machine.*

## Physics agreement, marker by marker

<!-- make_plots:physics -->
| Machine | CPU vs GPU | Reference GPU vs GPU | Reference CPU vs CPU |
| --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 745 fates differ (376 / 369), p 0.83; losses -1% (95% CI -6% to +5%); loss time ×1.003, p 0.7 | reference | reference |
<!-- /make_plots:physics -->

The comparisons are those described on the
[first benchmark's page](alpha-loss-wistell-a.md#physics-agreement-marker-by-marker).
Expect far more markers whose fate differs than in Wistell-A: about 10% of
these alphas are lost in 10 ms, and at that length their orbits are
chaotic, so roundoff decides many fates. Upstream's own run shows the
scale: on one A100, its double- and single-precision traces of the same
100,000 alphas end differently for 7,254 of them, split almost evenly
(3,633 / 3,621). What matters is whether the split stays even.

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
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 736 fates differ (366 / 370), p 0.91; losses +0% (95% CI -5% to +6%); loss time ×0.998, p 0.43 | 737 fates differ (370 / 367), p 0.94; losses -0% (95% CI -6% to +5%); loss time ×1.001, p 0.25 | 711 fates differ (368 / 343), p 0.37; losses -2% (95% CI -7% to +3%); loss time ×1.000, p 0.65 |

CUDA double vs CUDA single, the same 10,000 particles: 752 fates differ (365
/ 387), p 0.44; losses +2% (95% CI -3% to +7%); loss time ×1.001, p 0.12.

Reference: the first 10,000 particles of
`gpu_boozer_vacuum_tracing_particle_data.csv` (sha256 `6f7b05a00484`),
upstream firm3d's GPU examples on NERSC Perlmutter (NVIDIA A100 80 GB,
FIRM3D_GPU_BENCHMARK=1, 100,000 alphas), firm3d branch full-orbit at
15b55288, each traced in double and in single precision.
<!-- /make_plots:reference -->

Upstream's data are not in this repository, so only the maintainer can
regenerate this comparison; `references/perlmutter-a100.yaml` says
which run it is.
