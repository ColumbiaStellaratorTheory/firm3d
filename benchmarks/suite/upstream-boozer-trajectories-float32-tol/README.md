# Benchmark: upstream's Boozer trajectory example, float32 tolerance

[← All benchmarks](../../README.md)

The workload of
[upstream's Boozer trajectory example](../upstream-boozer-trajectories/README.md),
unchanged but for the Metal leg's tolerance: 1e-7 instead of upstream's
1e-8. The CPU leg stays at 1e-8.

Float32 resolves relative changes of about 1.2e-7, its machine epsilon. At
1e-8 the Metal leg's step control asks for more than the arithmetic can
deliver, so it shrinks steps to chase rounding: in this fork's earlier
measurements that made it about 2.3× slower, and some alphas that survive
in double precision are counted lost. At 1e-7 the Metal leg traces at the
finest tolerance float32 honours (its energy error over 10 ms is 2e-5 v0 in
the [collisional tolerance study](../upstream-boozer-collisional-tight/README.md)).

So this benchmark asks what the original cannot: how fast Metal traces and
saves these trajectories at an accuracy float32 can deliver. The speedup is
at each precision's own accuracy, not at matched tolerance, and the loss
comparison shows whether loosening Metal to 1e-7 costs any agreement with
the CPU's double-precision trace at 1e-8.

## Results

<!-- make_plots:summary -->
| Machine | Runs | CPU ranks | 5,000 × 1 ms: CPU / GPU | Speedup | 10,000 × 1 ms: CPU / GPU | Speedup | Lost, CPU / GPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 1 | 10 | 46.8 s / 5.6 s | 8.4× | 97.4 s / 9.4 s | 10.4× | 80 / 79 |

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
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 21 fates differ (11 / 10), p 1; losses -1% (95% CI -12% to +11%); loss time ×1.001, p 4.3e-06 | reference | reference |
<!-- /make_plots:physics -->

The comparisons are those described on the
[first benchmark's page](../alpha-loss-wistell-a/README.md#physics-agreement-marker-by-marker),
of the trajectories' final states. Each leg's results file also records how
many rows it saved (`saved_rows`).

## Markers at tmax

<!-- make_plots:survivors -->
| Machine | Traces | Paired | s | pitch | energy error |
| --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | CPU vs GPU | 9,910 | shift -2.2e-04 (-7.2e-04 to +2.8e-04); spread ×1.000; KS D 0.005, p 1; AD p ≥ 0.25 | shift +1.0e-03 (-7.4e-04 to +2.7e-03); spread ×1.000; KS D 0.007, p 0.98; AD p ≥ 0.25 | median abs 4.9e-05 (CPU) / 1.1e-04 (GPU); shift -1.4e-05 (-9.3e-05 to +6.6e-05) |
<!-- /make_plots:survivors -->

![Radial label, pitch, and energy error at tmax](plots/survivors.png)

*Markers confined at tmax on both backends: flux label, pitch, and energy error, CPU against GPU.*

The markers both backends keep to tmax are compared as described on the
[first benchmark's page](../alpha-loss-wistell-a/README.md#markers-at-tmax).
