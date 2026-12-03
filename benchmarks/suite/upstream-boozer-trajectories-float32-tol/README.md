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
*No runs of the current suite yet: see [Benchmark your Mac](../../README.md#benchmark-your-mac).*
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
*No runs of the current suite yet: see [Benchmark your Mac](../../README.md#benchmark-your-mac).*
<!-- /make_plots:physics -->

The comparisons are those described on the
[first benchmark's page](../alpha-loss-wistell-a/README.md#physics-agreement-marker-by-marker),
of the trajectories' final states. Each leg's results file also records how
many rows it saved (`saved_rows`).
