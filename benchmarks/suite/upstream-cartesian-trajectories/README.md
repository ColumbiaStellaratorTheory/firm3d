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
*No runs of the current suite yet: see [Benchmark your Mac](../../README.md#benchmark-your-mac).*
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
*No runs of the current suite yet: see [Benchmark your Mac](../../README.md#benchmark-your-mac).*
<!-- /make_plots:physics -->

The comparisons are those described on the
[first benchmark's page](../alpha-loss-wistell-a/README.md#physics-agreement-marker-by-marker),
of the trajectories' final states. Each leg's results file also records how
many rows it saved (`saved_rows`).
