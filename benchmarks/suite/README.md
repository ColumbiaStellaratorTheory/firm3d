# The benchmark suite

[← All benchmarks](../README.md)

Each folder here is one benchmark: its workload (`config.yaml`), its page
(`README.md`, with tables that `make_plots.py` fills in), and its figures
(`plots/`). Every benchmark has two legs, run one after the other on the
same Mac:

- **CPU:** a double-precision tracer, with MPI ranks spread over every
  physical core (capped by the memory each rank needs, as its config says;
  skipped if the memory free as the leg starts cannot hold the ranks).
- **Metal:** the fork's Metal GPU tracer in single precision.

Both legs trace the same particles. Each first traces the scaling
ensembles, timed, which give wall time against ensemble size and hence the
speedup of the GPU over the CPU; then the validation ensemble, whose
results are compared, without a verdict, with the other leg's and, where
upstream's CUDA run of the example is on file
(`../references/perlmutter-a100.yaml`), with that run's too.
conservation-qh, an accuracy test, works differently (see below). Each page
gives the details. Unless stated otherwise the particles are 3.52 MeV
fusion-birth alphas, born on a D–T reactivity profile, uniform in pitch,
and lost when they cross s = 1.

## Upstream's GPU CI examples

These seven are the examples that upstream firm3d's GPU CI runs as
regression tests (`.github/scripts/run_gpu_tests.sh`). Each benchmark
keeps the example's field, table, tolerance and tracing time, and traces up
to 10,000 of its particles (upstream traces 100,000).

**[upstream-boozer-vacuum](upstream-boozer-vacuum/README.md).** This is
`examples/gpu_boozer_vacuum_tracing`: alphas in the ARIES-CS vacuum field,
integrated with the vacuum guiding-centre equations in Boozer coordinates,
on a 15³ field table, at tolerance 1e-6, for 10 ms. It measures the
scaling and speedup, and compares the loss-fraction curve and each
marker's fate (lost or confined, and when) with the CPU's and with CUDA's
double- and single-precision runs. The particles are CUDA's own first
10,000.

**[upstream-boozer-finitebeta](upstream-boozer-finitebeta/README.md).**
This is `examples/gpu_boozer_finitebeta_tracing`: the same workload in the
ARIES-CS field at finite beta, with the full guiding-centre equations
including the Boozer K term (the CPU's `gc` mode, and Metal's finite-beta
kernel). It measures the same quantities as the vacuum benchmark, and it
compares with CUDA.

**[upstream-saw](upstream-saw/README.md).** This is
`examples/gpu_saw_tracing`: alphas in the ATEN vacuum field under shear
Alfvén waves. The waves are upstream's AE3D eigenmode, five harmonics at
51,000 rad/s with a peak normal perturbation of 5e-3 B0. They do work on
the alphas, so both legs trace the perturbed equations from each alpha's
magnetic moment at birth, and the energy is free to change. The benchmark
measures scaling, speedup, and losses against the CPU and CUDA, for
CUDA's own first 10,000 alphas.

**[upstream-saw-nok](upstream-saw-nok/README.md).** This is
`examples/gpu_saw_nok_tracing`: the same waves on the ARIES-CS field at
finite beta with K dropped (the no-K equations, on both legs). It measures
the same quantities as upstream-saw.

**[upstream-boozer-collisional](upstream-boozer-collisional/README.md).**
This is `examples/gpu_boozer_collisional_tracing`: alphas in the ATEN
vacuum field for 10 ms at tolerance 1e-6, with Monte Carlo Coulomb
collisions on deuterium, tritium and electrons (n_e = 10²⁰ m⁻³ (1 − s⁵),
T = 11.5 keV (1 − s)). Collisions are random, so the traces are compared
as distributions, not marker by marker. The benchmark compares the final
speed, pitch and flux label against the CPU and CUDA, using a paired shift
with a confidence interval, and Kolmogorov–Smirnov and Anderson–Darling
tests. It also measures scaling and speedup.

**[upstream-cartesian](upstream-cartesian/README.md).** This is
`examples/gpu_cartesian_tracing`: alphas in the Biot–Savart field of the
ATEN coil set, on a cylindrical grid of 16 radial points, traced in
Cartesian coordinates. The alphas start on the s = 0.3 surface, are traced
for 10 ms at tolerance 1e-6, and are lost at the plasma boundary of
`wout_aten_rescaled.nc`. The CPU leg is firm3d's Cartesian tracer, added
in this fork (simsopt's guiding-centre tracer, ported; upstream firm3d has
no CPU tracer in Cartesian coordinates), as in all the Cartesian
benchmarks. The benchmark measures scaling, speedup, and losses against
the CPU. Upstream's example
draws its alphas unseeded, so its CUDA run is compared in summary, not
particle by particle.

**[upstream-cartesian-collisional](upstream-cartesian-collisional/README.md).**
This is `examples/gpu_cartesian_collisional_tracing`: the collisional
alphas above, mapped to Cartesian coordinates and traced in the coil
field. Profiles are read at a flux label taken from the nearest of 48
surfaces, as upstream does. The CPU leg is firm3d's Cartesian collisional
tracer, added in this fork: simsopt's guiding-centre tracer with the
collision kick of firm3d's Boozer CPU tracer, the same alphas in the same
field. The benchmark measures scaling and speedup, and compares final-state
distributions with the CPU and with CUDA's run of the same alphas in the
same field.

## Upstream's other GPU examples

These two save every particle's trajectory. They are not in upstream's CI,
and no CUDA run of them is on file, so their two legs are compared only
with each other. Both keep upstream's tolerance of 1e-8. That is finer
than float32 resolves, so it costs the Metal leg time and can turn
survivors into spurious losses. Each has a float32-tolerance variant
(below).

**[upstream-boozer-trajectories](upstream-boozer-trajectories/README.md).**
This is `examples/gpu_boozer_trajectories`: 10,000 alphas in the ATEN
field for 1 ms, with every particle's state saved every microsecond. The
benchmark times tracing and saving together, and also measures scaling,
speedup, and losses. The CPU leg is firm3d's Boozer tracer, which saves at
the same interval.

**[upstream-cartesian-trajectories](upstream-cartesian-trajectories/README.md).**
This is `examples/gpu_cartesian_trajectories`: 1,000 alphas in the ATEN
coil field (a grid of 30 radial points), from the s = 0.3 surface, traced
for 0.1 ms with every state saved every microsecond. The benchmark measures
the same quantities; both legs save about one row per microsecond.

## Variants of upstream examples

Each changes only the tolerance of an upstream workload, so that each leg
traces at an accuracy its precision honours.

**[upstream-boozer-trajectories-float32-tol](upstream-boozer-trajectories-float32-tol/README.md)
and
[upstream-cartesian-trajectories-float32-tol](upstream-cartesian-trajectories-float32-tol/README.md).**
These are the two trajectory workloads with the Metal leg at 1e-7, the
finest tolerance float32 resolves, and the CPU leg at upstream's 1e-8. They
measure how fast Metal traces and saves the trajectories at an accuracy
float32 can deliver, and whether loosening Metal to 1e-7 costs any
agreement in losses with the CPU's double-precision trace.

**[upstream-boozer-collisional-tight](upstream-boozer-collisional-tight/README.md).**
This is the Boozer collisional workload at the loosest tolerance at which
each leg conserves energy: 1e-8 on the CPU and 1e-7 on Metal, instead of
1e-6. At 1e-6 the orbit integration alone slows the alphas by 4–5e-3 v0
in 10 ms, which is the whole CPU–GPU speed gap the comparison resolves. At
these tolerances the comparison measures the collision operators
themselves.

**[upstream-cartesian-collisional-tight](upstream-cartesian-collisional-tight/README.md).**
This is the Cartesian collisional workload with both legs at 1e-7, the
loosest tolerance at which each conserves energy, instead of 1e-6. At 1e-6
the orbit integration alone speeds the alphas up by 6e-4 v0 (CPU) and
2e-3 v0 (Metal) in 10 ms, which is the whole CPU–GPU speed gap the
comparison resolves. At 1e-7 the comparison measures the collision
operators themselves, at matched tolerance.

## The fork's own benchmarks

**[alpha-loss-wistell-a](alpha-loss-wistell-a/README.md).** This is the
fork's original production benchmark. It traces alphas in the Wistell-A
vacuum field scaled to ARIES-CS size, on a 48³ field table, at tolerance
1e-6. Ensembles of up to 10,000 are traced for 1 ms to measure scaling and
speedup, and 5,000 for 10 ms to compare loss-fraction curves and each
marker's fate between the CPU (float64) and the GPU (float32).

**[conservation-qh](conservation-qh/README.md).** This is an accuracy test
against a ground truth rather than against the other leg. In the 2.5%-beta
quasi-helical field of Landreman & Buller, with quasi-symmetry enforced and
K dropped, the guiding-centre equations conserve p_η exactly. Any drift is
therefore numerical error. It traces 5,000 alphas, uniform in volume, for
0.1 ms at every
combination of field resolution (16³ to 64³) and tolerance (1e-4 to 1e-10).
For each combination it measures the median drift of p_η, divided by
q·|ψ_edge|, together with the wall time. This shows how close float32 gets
to float64 accuracy and what each costs.
