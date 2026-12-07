# Benchmark: upstream's Cartesian trajectory example

[← All benchmarks](../../README.md)

The workload of upstream firm3d's `examples/gpu_cartesian_trajectories`:
1,000 alphas in the ATEN coil field (interpolated on a cylindrical grid of
30 radial points) in Cartesian coordinates, launched from the s = 0.3
surface and traced for 0.1 ms at tolerance 1e-8, with every particle's state
saved every microsecond, as the example saves them, rather than only its
end. The legs time the tracing and the saving together. The CPU leg is firm3d's double-precision Cartesian tracer
(`firm3d.field.cartesian_collisions` without collisions, added in this
fork; see [upstream's Cartesian example](../upstream-cartesian/README.md)).
Both legs save about one row per microsecond: the CPU leg the state at
every multiple of the interval, from the step's dense output, as firm3d's
Boozer tracer saves; the Metal leg, as upstream's GPU code, the state at the
first step boundary at or after it, up to one step late.

The example is not one of those upstream's GPU CI runs, and no CUDA run of it
is on file, so this benchmark compares the two legs only. Tolerance 1e-8 is
upstream's and is kept, though it is finer than float32 resolves: the Metal
leg's step control then chases rounding, which costs it time (about 2.3× in
this fork's earlier measurements) and can turn survivors into spurious
losses. [Its float32-tolerance variant](../upstream-cartesian-trajectories-float32-tol/README.md)
traces the Metal leg at 1e-7 instead, the finest tolerance float32 honours.

## Results

<!-- make_plots:summary -->
| Machine | Runs | CPU ranks | 500 × 0.1 ms: CPU / GPU | Speedup | 1,000 × 0.1 ms: CPU / GPU | Speedup | Lost, CPU / GPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 2 | 8 | 0.2 s / 0.2 s | 1.1× | 0.4 s / 0.2 s | 1.9× | 0 / 0 |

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
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | CPU vs GPU | 1,000 | shift +1.8e-03 (-7.9e-05 to +3.6e-03); spread ×1.028; KS D 0.016, p 1; AD p ≥ 0.25 | shift -1.8e-04 (-3.8e-04 to +1.9e-05); spread ×1.000; KS D 0.005, p 1; AD p ≥ 0.25 | median abs 3.1e-07 (CPU) / 5.3e-07 (GPU); shift +4.3e-08 (-4.5e-10 to +8.6e-08) |
<!-- /make_plots:survivors -->

![Radial label, pitch, and energy error at tmax](plots/survivors.png)

*Markers confined at tmax on both backends: depth inside the boundary, pitch, and energy error, CPU against GPU.*

The markers both backends keep to tmax are compared as described on the
[first benchmark's page](../alpha-loss-wistell-a/README.md#markers-at-tmax).
No marker is lost here, so this comparison is the physics check, and
the at-a-glance table reports it. The radial label is the depth inside
the plasma boundary: the final states are Cartesian and hold no flux
label.
