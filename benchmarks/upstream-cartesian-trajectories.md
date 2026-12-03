# Benchmark: upstream's Cartesian trajectory example

[← All benchmarks](README.md)

The workload of upstream firm3d's `examples/gpu_cartesian_trajectories`:
1,000 alphas in the ATEN coil field (interpolated on a cylindrical grid of
30 radial points) in Cartesian coordinates, launched from the s = 0.3
surface and traced for 0.1 ms at tolerance 1e-8, with every particle's state
saved every microsecond, as the example saves them, rather than only its
end. The legs time the tracing and the saving together. The CPU leg is
simsopt's double-precision guiding-centre tracer, which takes no save
interval and records every accepted step instead, so the CPU leg times more
output than the Metal leg's every microsecond; the Metal leg saves every
microsecond in single precision.

The example is not one of those upstream's GPU CI runs, and no CUDA run of it
is on file, so this benchmark compares the two legs only. Tolerance 1e-8 is
upstream's and is kept, though it is finer than float32 resolves: the Metal
leg's step control then chases rounding, which costs it time (about 2.3× in
this fork's earlier measurements) and can turn survivors into spurious
losses. A per-leg tolerance (`tracing.tol: {cpu: 1.0e-8, metal: 1.0e-7}`),
in a copy of the config under a new name, would give a variant that avoids
it, as `upstream-boozer-collisional-tight` does for collisions.

## Results

<!-- make_plots:summary -->
*No runs of the current suite yet: see [Benchmark your Mac](README.md#benchmark-your-mac).*
<!-- /make_plots:summary -->

![Wall time vs ensemble size](plots/upstream-cartesian-trajectories/scaling.png)

*Scaling leg: wall time against ensemble size (log–log), and the speedup,
saving included.*

![Loss fraction vs time](plots/upstream-cartesian-trajectories/validation.png)

*Validation leg: cumulative loss fraction of 1,000 alphas over 0.1 ms.*

![Metal GPU wall time by machine](plots/upstream-cartesian-trajectories/gpu_machines.png)

*GPU wall time alone, one line per machine.*

## Physics agreement, marker by marker

<!-- make_plots:physics -->
*No runs of the current suite yet: see [Benchmark your Mac](README.md#benchmark-your-mac).*
<!-- /make_plots:physics -->

The comparisons are those described on the
[first benchmark's page](alpha-loss-wistell-a.md#physics-agreement-marker-by-marker),
of the trajectories' final states. Each leg's results file also records how
many rows it saved (`saved_rows`).
