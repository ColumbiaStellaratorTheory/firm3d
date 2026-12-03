# Benchmark: upstream's Boozer trajectory example

[← All benchmarks](README.md)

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
losses. A per-leg tolerance (`tracing.tol: {cpu: 1.0e-8, metal: 1.0e-7}`),
in a copy of the config under a new name, would give a variant that avoids
it, as `upstream-boozer-collisional-tight` does for collisions.

## Results

<!-- make_plots:summary -->
*No runs of the current suite yet: see [Benchmark your Mac](README.md#benchmark-your-mac).*
<!-- /make_plots:summary -->

![Wall time vs ensemble size](plots/upstream-boozer-trajectories/scaling.png)

*Scaling leg: wall time against ensemble size (log–log), and the speedup,
saving included.*

![Loss fraction vs time](plots/upstream-boozer-trajectories/validation.png)

*Validation leg: cumulative loss fraction of 10,000 alphas over 1 ms.*

![Metal GPU wall time by machine](plots/upstream-boozer-trajectories/gpu_machines.png)

*GPU wall time alone, one line per machine.*

## Physics agreement, marker by marker

<!-- make_plots:physics -->
*No runs of the current suite yet: see [Benchmark your Mac](README.md#benchmark-your-mac).*
<!-- /make_plots:physics -->

The comparisons are those described on the
[first benchmark's page](alpha-loss-wistell-a.md#physics-agreement-marker-by-marker),
of the trajectories' final states. Each leg's results file also records how
many rows it saved (`saved_rows`).
