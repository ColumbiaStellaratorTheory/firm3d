# Benchmark: upstream's Cartesian collisional example

[← All benchmarks](README.md)

The workload of upstream firm3d's `examples/gpu_cartesian_collisional_tracing`,
one of the seven examples upstream's GPU CI runs as a regression test, with
its benchmark settings: fusion-birth alphas traced for 10 ms at tolerance
1e-6 in the ATEN coil field (`coils.curves_22_7_21`, interpolated on a
cylindrical grid of 15 radial points) in Cartesian coordinates, with Monte
Carlo Coulomb collisions on deuterium, tritium and electrons: n_e = 10²⁰ m⁻³
(1 − s⁵), T = 11.5 keV (1 − s). The Cartesian state carries no flux label, so
the profiles are read at one tabulated beside the field: s mapped from the
ATEN equilibrium on a grid of 48 surfaces (s from 0.02 to 1), answered by the
nearest grid point, as upstream builds it.

The alphas are the [Boozer collisional benchmark's](upstream-boozer-collisional.md):
the example samples them in Boozer coordinates of the same equilibrium, with
the same seed and profiles, and maps them to Cartesian ones. This
benchmark's first 10,000 are upstream's to the last bit of rounding.

## Two legs, two workloads

No CPU tracer does collisions in Cartesian coordinates: firm3d's is in
Boozer coordinates, and simsopt's tracer has no collisions. So the CPU leg
traces these alphas in Boozer coordinates, in the equilibrium field
(`bench_cpu_collisions.py`, as the Boozer collisional benchmark does), while
the Metal leg traces them in the coil field. That is upstream's own
cross-coordinate check (ported to Metal in
`tests/field/test_metal_collisions.py`): the two should slow and scatter the
alphas alike. But the coil field is not the equilibrium, and the two legs
trace different equations of motion, so their wall times are of different
workloads: the pages quote no CPU/GPU speedup for this benchmark, only both
times. Upstream's CUDA run traces the same alphas in the same coil field, so
the comparison with it below is like for like.

The flux label limits the comparison of s: the Metal leg's (and CUDA's) s at
the end is the nearest of 48 surfaces 0.02 apart, never below 0.02, while the
CPU leg's is exact.

## Results

<!-- make_plots:summary -->
*No runs of the current suite yet: see [Benchmark your Mac](README.md#benchmark-your-mac).*
<!-- /make_plots:summary -->

![Wall time vs ensemble size](plots/upstream-cartesian-collisional/scaling.png)

*Scaling leg: wall time against ensemble size (log–log). The CPU leg traces
Boozer coordinates, so the lower panel's ratio is not a speedup.*

![Final-state distributions](plots/upstream-cartesian-collisional/distributions.png)

*Validation leg: speed, pitch and flux label at 10 ms of the alphas
confined until then, per backend.*

![Metal GPU wall time by machine](plots/upstream-cartesian-collisional/gpu_machines.png)

*GPU wall time alone, one line per machine.*

## Physics agreement, in distribution

As on [the Boozer collisional page](upstream-boozer-collisional.md#physics-agreement-in-distribution):
paired mean shift with its 95% interval, spread ratio, KS and
Anderson–Darling, over the alphas confined in both traces. Here CPU against
GPU compares two fields as well as two tracers: in upstream's CUDA runs,
the coil field leaves the alphas at a mean v / v0 of 0.9665 after 10 ms
against the equilibrium's 0.9603, so expect a shift of that order.

<!-- make_plots:distributions -->
*No runs of the current suite yet: see [Benchmark your Mac](README.md#benchmark-your-mac).*
<!-- /make_plots:distributions -->

## Upstream's CUDA run, for reference

One run of the example on NERSC Perlmutter (NVIDIA A100 80 GB,
`FIRM3D_GPU_BENCHMARK=1`, firm3d branch `full-orbit` at `15b55288`),
collisions traced in double, as upstream's GPU always traces them:

| 100,000 alphas × 10 ms | Lost | Tracing time |
| --- | --- | --- |
| CUDA, double | 0.073% | 43.0 s |

Its first 10,000 alphas are this benchmark's, traced in the same coil field
with the same flux label, so each machine's GPU trace compares with it like
for like.

<!-- make_plots:reference -->
*No runs of the current suite yet: see [Benchmark your Mac](README.md#benchmark-your-mac).*
<!-- /make_plots:reference -->

Upstream's data are not in this repository, so only the maintainer can
regenerate this comparison; `references/perlmutter-a100.yaml` says
which run it is.
