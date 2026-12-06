# Benchmark: upstream's Cartesian trajectory example, float32 tolerance

[← All benchmarks](../../README.md)

The workload of
[upstream's Cartesian trajectory example](../upstream-cartesian-trajectories/README.md),
unchanged but for the Metal leg's tolerance: 1e-7 instead of upstream's
1e-8. The CPU leg, firm3d's double-precision Cartesian tracer, stays at
1e-8.

Float32 resolves relative changes of about 1.2e-7, its machine epsilon. At
1e-8 the Metal leg's step control asks for more than the arithmetic can
deliver, so it shrinks steps to chase rounding, which costs it time and can
count surviving alphas as lost. At 1e-7 the Metal leg traces at the finest
tolerance float32 honours.

So this benchmark asks how fast Metal traces and saves these trajectories at
an accuracy float32 can deliver. The speedup is at each precision's own
accuracy, not at matched tolerance. Both legs save about one row per
microsecond, as in the original.

## Results

<!-- make_plots:summary -->
| Machine | Runs | CPU ranks | 500 × 0.1 ms: CPU / GPU | Speedup | 1,000 × 0.1 ms: CPU / GPU | Speedup | Lost, CPU / GPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 1 | 8 | 0.2 s / 0.2 s | 1.1× | 0.4 s / 0.2 s | 1.9× | 0 / 0 |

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

*Validation leg: cumulative loss fraction of 1,000 alphas over 0.1 ms.*

![Metal GPU wall time by machine](plots/gpu_machines.png)

*GPU wall time alone, one line per machine.*

## Physics agreement, marker by marker

<!-- make_plots:physics -->
| Machine | CPU vs GPU | Reference GPU vs GPU | Reference CPU vs CPU |
| --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | no marker lost in either trace | reference | reference |
<!-- /make_plots:physics -->

The comparisons are those described on the
[first benchmark's page](../alpha-loss-wistell-a/README.md#physics-agreement-marker-by-marker),
of the trajectories' final states. Each leg's results file also records how
many rows it saved (`saved_rows`).

## Markers at tmax

<!-- make_plots:survivors -->
| Machine | Traces | Paired | depth inside boundary [m] | pitch | energy error |
| --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | CPU vs GPU | 1,000 | shift +2.3e-03 (-1.1e-04 to +4.7e-03); spread ×1.041; KS D 0.018, p 1; AD p ≥ 0.25 | shift -3.1e-04 (-6.5e-04 to +2.3e-05); spread ×1.000; KS D 0.006, p 1; AD p ≥ 0.25 | median abs 3.1e-07 (CPU) / 2.2e-06 (GPU); shift -4.8e-07 (-7.0e-07 to -2.7e-07) |
<!-- /make_plots:survivors -->

![Radial label, pitch, and energy error at tmax](plots/survivors.png)

*Markers confined at tmax on both backends: depth inside the boundary, pitch, and energy error, CPU against GPU.*

The markers both backends keep to tmax are compared as described on the
[first benchmark's page](../alpha-loss-wistell-a/README.md#markers-at-tmax).
No marker is lost here, so this comparison is the physics check, and
the at-a-glance table reports it. The radial label is the depth inside
the plasma boundary: the final states are Cartesian and hold no flux
label.
