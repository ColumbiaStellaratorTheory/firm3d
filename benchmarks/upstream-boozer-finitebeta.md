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
<!-- markdownlint-disable MD013 -->
| Machine | CPU ranks | 5,000 × 10 ms: CPU / GPU | Speedup | 10,000 × 10 ms: CPU / GPU | Speedup | Lost, CPU / GPU |
| --- | --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 10 | 360.7 s / 16.8 s | 21.4× | 627.6 s / 32.9 s | 19.1× | 1071 / 1077 |
<!-- markdownlint-enable MD013 -->
<!-- /make_plots:summary -->

![Wall time vs ensemble size](plots/upstream-boozer-finitebeta/scaling.png)

*Scaling leg: wall time against ensemble size (log–log), and the speedup.*

![Loss fraction vs time](plots/upstream-boozer-finitebeta/validation.png)

*Validation leg: cumulative loss fraction of 10,000 alphas over 10 ms.*

![Metal GPU wall time by machine](plots/upstream-boozer-finitebeta/gpu_machines.png)

*GPU wall time alone, one line per machine.*

## Physics agreement, marker by marker

<!-- make_plots:physics -->
<!-- markdownlint-disable MD013 -->
| Machine | CPU vs GPU | Reference GPU vs GPU | Reference CPU vs CPU |
| --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 760 fates differ (377 / 383), p 0.86; losses +1% (95% CI -5% to +6%); loss time ×1.007, p 0.053 | reference | reference |
<!-- markdownlint-enable MD013 -->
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
