# Benchmark: upstream's Boozer finite-beta example

[← All benchmarks](README.md)

The workload of upstream firm3d's
`examples/gpu_boozer_finitebeta_tracing`, one of the seven examples
upstream's GPU CI runs as a regression test
(`.github/scripts/run_gpu_tests.sh`): fusion-birth alphas in the ARIES-CS
equilibrium (`boozmn_ariescs_low_res.nc`) at finite beta, a 15³ table,
tolerance 1e-6, 10 ms, seeded sampling (seed 1). The vacuum field is not
enforced (`enforce_vacuum: false`), so both backends integrate the full
guiding-centre equations, K included: the CPU's `gc` mode and Metal's
finite-beta kernel. Otherwise the workload is that of
[upstream's Boozer vacuum example](upstream-boozer-vacuum.md).

As in the example, the GPU table is built from the radial interpolant
(`gpu_table_from: radial_interpolant` in `upstream-boozer-finitebeta.yaml`),
while the CPU traces the 15³ interpolated field, so the two backends see
slightly different tables of one field.

Upstream traces 100,000 alphas; this benchmark traces up to 10,000, which
keeps the CPU leg to minutes. The sampling is upstream's, and an ensemble
of n alphas is the first n of upstream's 100,000: their start positions
are bitwise those of upstream's run, and their parallel speeds agree to
the last bit.

## Results

<!-- make_plots:summary -->
*No runs of the current suite yet: see [Benchmark your Mac](README.md#benchmark-your-mac).*
<!-- /make_plots:summary -->

![Wall time vs ensemble size](plots/upstream-boozer-finitebeta/scaling.png)

*Scaling leg: wall time against ensemble size (log–log), and the speedup.*

![Loss fraction vs time](plots/upstream-boozer-finitebeta/validation.png)

*Validation leg: cumulative loss fraction of 10,000 alphas over 10 ms.*

![Metal GPU wall time by machine](plots/upstream-boozer-finitebeta/gpu_machines.png)

*GPU wall time alone, one line per machine.*

## Physics agreement, marker by marker

<!-- make_plots:physics -->
*No runs of the current suite yet: see [Benchmark your Mac](README.md#benchmark-your-mac).*
<!-- /make_plots:physics -->

The comparisons are those described on the
[first benchmark's page](alpha-loss-wistell-a.md#physics-agreement-marker-by-marker).
Expect far more markers whose fate differs than in Wistell-A: about 11% of
these alphas are lost in 10 ms, and at that length their orbits are
chaotic, so roundoff decides many fates. Upstream's own run shows the
scale: on one A100, its double- and single-precision traces of the same
100,000 alphas end differently for 7,324 of them, split almost evenly
(3,692 / 3,632). What matters is whether the split stays even.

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
*No runs of the current suite yet: see [Benchmark your Mac](README.md#benchmark-your-mac).*
<!-- /make_plots:reference -->

Upstream's data are not in this repository, so only the maintainer can
regenerate this comparison; `references/perlmutter-a100.yaml` says
which run it is.
