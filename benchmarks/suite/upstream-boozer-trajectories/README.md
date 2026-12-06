# Benchmark: upstream's Boozer trajectory example

[← All benchmarks](../../README.md)

The workload of upstream firm3d's `examples/gpu_boozer_trajectories`: 10,000
alphas in the ATEN equilibrium (`boozmn_aten_rescaled.nc`), a 15³ table of
the radial interpolant for the GPU, traced for 1 ms at tolerance 1e-8, with
every particle's state saved every microsecond, as the example saves them,
rather than only its end. The legs time the tracing and the saving together.
The CPU leg is firm3d's double-precision Boozer tracer, which takes the same
save interval, so the two legs save alike; the Metal leg saves every
microsecond in single precision.

The example is not one of those upstream's GPU CI runs, and no CUDA run of it
is on file, so this benchmark compares the two legs only. Tolerance 1e-8 is
upstream's and is kept, though it is finer than float32 resolves: the Metal
leg's step control then chases rounding, which costs it time (about 2.3× in
this fork's earlier measurements) and can turn survivors into spurious
losses. [Its float32-tolerance variant](../upstream-boozer-trajectories-float32-tol/README.md)
traces the Metal leg at 1e-7 instead, the finest tolerance float32 honours.

## Results

<!-- make_plots:summary -->
| Machine | Runs | CPU ranks | 5,000 × 1 ms: CPU / GPU | Speedup | 10,000 × 1 ms: CPU / GPU | Speedup | Lost, CPU / GPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 1 | 10 | 47.8 s / 7.0 s | 6.8× | 95.5 s / 11.5 s | 8.3× | 80 / 82 |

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

*Scaling leg: wall time against ensemble size (log–log), and the speedup,
saving included.*

![Loss fraction vs time](plots/validation.png)

*Validation leg: cumulative loss fraction of 10,000 alphas over 1 ms.*

![Metal GPU wall time by machine](plots/gpu_machines.png)

*GPU wall time alone, one line per machine.*

## Physics agreement, marker by marker

<!-- make_plots:physics -->
| Machine | CPU vs GPU | Reference GPU vs GPU | Reference CPU vs CPU |
| --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 14 fates differ (6 / 8), p 0.79; losses +2% (95% CI -6% to +12%); loss time ×1.001, p 9.1e-05 | reference | reference |
<!-- /make_plots:physics -->

The comparisons are those described on the
[first benchmark's page](../alpha-loss-wistell-a/README.md#physics-agreement-marker-by-marker),
of the trajectories' final states. Each leg's results file also records how
many rows it saved (`saved_rows`).

## Markers at tmax

<!-- make_plots:survivors -->
| Machine | Traces | Paired | s | pitch | energy error |
| --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | CPU vs GPU | 9,912 | shift -3.5e-04 (-8.0e-04 to +9.9e-05); spread ×1.001; KS D 0.005, p 1; AD p ≥ 0.25 | shift -6.8e-04 (-2.2e-03 to +8.8e-04); spread ×1.000; KS D 0.007, p 0.98; AD p ≥ 0.25 | median abs 4.9e-05 (CPU) / 4.1e-05 (GPU); shift -6.2e-06 (-8.1e-05 to +6.9e-05) |
<!-- /make_plots:survivors -->

![Radial label, pitch, and energy error at tmax](plots/survivors.png)

*Markers confined at tmax on both backends: flux label, pitch, and energy error, CPU against GPU.*

The markers both backends keep to tmax are compared as described on the
[first benchmark's page](../alpha-loss-wistell-a/README.md#markers-at-tmax).
