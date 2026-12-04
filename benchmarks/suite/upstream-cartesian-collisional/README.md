# Benchmark: upstream's Cartesian collisional example

[← All benchmarks](../../README.md)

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

The alphas are the [Boozer collisional benchmark's](../upstream-boozer-collisional/README.md):
the example samples them in Boozer coordinates of the same equilibrium, with
the same seed and profiles, and maps them to Cartesian ones. This
benchmark's first 10,000 are upstream's to the last bit of rounding.

## The CPU leg

Until 2026-12-03 no CPU tracer did collisions in Cartesian coordinates:
upstream firm3d's CPU tracers are Boozer-only, and simsopt's tracer has no
collisions. The CPU leg is now firm3d's Cartesian collisional tracer
(`firm3d.field.cartesian_collisions`, added in this fork): simsopt's
guiding-centre tracer in a vacuum field, its C++ ported under simsopt's MIT
licence, with the collision kick of firm3d's Boozer CPU tracer after every
accepted step and the profiles read at the same flux label as the Metal
leg's. Both legs trace the same alphas in the same coil field with the same
collision model, so the speedup is like for like, as for the other
benchmarks.

Two differences remain, both small:

- **Loss surface.** The CPU leg stops a particle where the boundary
  classifier's own interpolant of the signed distance (degree 2 on a 0.1 m
  grid over the whole torus) turns negative, as simsopt does; the GPU kernels
  read the distance tabulated on the field's grid. The two interpolate the
  same function, so a particle grazing the boundary may be lost on one leg
  and not the other.
- **CPU baseline.** With collisions off, this CPU tracer runs about twice as
  fast as simsopt's own (measured on the M4, 2026-12-03, across the
  Cartesian benchmarks' fields and tolerances), because it calls its
  interpolants directly rather than through simsopt's field interface. A
  faster CPU baseline gives a smaller, more conservative speedup; the
  collisionless Cartesian benchmarks run the same tracer, without
  collisions, so all the Cartesian speedups share that baseline.

## Results

<!-- make_plots:summary -->
*No runs of the current suite yet: see [Benchmark your Mac](../../README.md#benchmark-your-mac).*
<!-- /make_plots:summary -->

![Wall time vs ensemble size](plots/scaling.png)

*Scaling leg: wall time against ensemble size (log–log), and the speedup.*

![Final-state distributions](plots/distributions.png)

*Validation leg: speed, pitch and flux label at 10 ms of the alphas
confined until then, per backend.*

![Metal GPU wall time by machine](plots/gpu_machines.png)

*GPU wall time alone, one line per machine.*

## Physics agreement, in distribution

As on [the Boozer collisional page](../upstream-boozer-collisional/README.md#physics-agreement-in-distribution):
paired mean shift with its 95% interval, spread ratio, KS and
Anderson–Darling, over the alphas confined in both traces. Both legs read
the flux label at the end point from the nearest of 48 surfaces 0.02 apart,
so s compares in steps of 0.02, never below 0.02.

<!-- make_plots:distributions -->
*No runs of the current suite yet: see [Benchmark your Mac](../../README.md#benchmark-your-mac).*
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
*No runs of the current suite yet: see [Benchmark your Mac](../../README.md#benchmark-your-mac).*
<!-- /make_plots:reference -->

Upstream's data are not in this repository, so only the maintainer can
regenerate this comparison; `references/perlmutter-a100.yaml` says
which run it is.
