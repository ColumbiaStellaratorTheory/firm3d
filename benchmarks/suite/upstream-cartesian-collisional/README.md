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
collision model, so the speedup compares like with like, but for the
integration error of upstream's tolerance (below the results).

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
| Machine | Runs | CPU ranks | 5,000 × 10 ms: CPU / GPU | Speedup | 10,000 × 10 ms: CPU / GPU | Speedup | Lost, CPU / GPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 2 | 7 | 76.1 s / 9.3 s | 8.2× | 151.6 s / 17.2 s | 8.8× | 3 / 2 |

Timings are each machine's medians over its runs of this benchmark (Runs), each of which
times the GPU's ensembles 3 times, and the CPU's of up to 1,000 particles. A timing
taken while other processes left its leg less than 90% of the cores it uses (the CPU
leg's ranks, one for the GPU leg's host thread), or while the Mac was warm, is left out
of a median when the machine has a timing without either; † marks a median of such
timings alone, drawn hollow in the plots, where bars span a timing's repeats and runs.
Repeats of the same CPU work on an M4 MacBook Pro in use varied by up to 20%
(2026-12-03), so smaller differences between two timings are within the noise.

**Speedup not like for like** on MacBook Pro (Mac16,1) · Apple M4 · CPU 10
(4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1: at tol 1e-6, the GPU's mean
speed at tmax differs from the CPU's by +1.3e-03 v0 (95% CI +1.1e-03 to
+1.6e-03), beyond the sampling noise, so at this setting the two backends do
not trace the same physics. The text below says why, where it is known.
<!-- /make_plots:summary -->

**This speedup is at upstream's tolerance, 1e-6, which biases the
physics.** In the first full run (2026-12-05) the GPU's alphas end 1.3e-3
v0 faster than the CPU's, 95% interval +1.1e-3 to +1.6e-3, while Metal
agrees with upstream's CUDA run within its interval. The cause is the orbit
integration at 1e-6, which conserves energy differently on the two
backends: in the
[collisionless Cartesian benchmark](../upstream-cartesian/README.md#markers-at-tmax)
(the same coils, tolerance and 10 ms, a 16³ rather than 15³ table, no
collisions), the GPU's markers end with 3.1e-3 more energy than the CPU's
on average, 1.5e-3 in speed, about the gap here. A tight-tolerance
variant, as for [the Boozer example](../upstream-boozer-collisional-tight/README.md),
should remove it; none has been run yet.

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
| Machine | Traces | Paired | v / v0 | pitch | s |
| --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | CPU vs GPU | 9,996 | shift +1.3e-03 (+1.1e-03 to +1.6e-03); spread ×1.023; KS D 0.048, p 2.3e-10; AD p ≤ 0.001 | shift -6.4e-04 (-3.6e-03 to +2.3e-03); spread ×1.001; KS D 0.005, p 1; AD p ≥ 0.25 | shift +1.6e-03 (+5.3e-04 to +2.7e-03); spread ×1.005; KS D 0.011, p 0.64; AD p ≥ 0.25 |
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
| Machine | Traces | Paired | v / v0 | pitch | s |
| --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | CUDA double vs CPU | 9,994 | shift -1.1e-03 (-1.4e-03 to -8.9e-04); spread ×0.988; KS D 0.047, p 7.3e-10; AD p ≤ 0.001 | shift +2.4e-03 (-4.8e-04 to +5.4e-03); spread ×0.998; KS D 0.007, p 0.95; AD p ≥ 0.25 | shift -2.2e-03 (-3.3e-03 to -1.2e-03); spread ×0.993; KS D 0.011, p 0.6; AD p ≥ 0.25 |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | CUDA double vs GPU | 9,996 | shift +1.7e-04 (-8.4e-05 to +4.2e-04); spread ×1.009; KS D 0.018, p 0.078; AD p 0.22 | shift +1.9e-03 (-1.1e-03 to +4.9e-03); spread ×0.999; KS D 0.006, p 0.99; AD p ≥ 0.25 | shift -6.2e-04 (-1.7e-03 to +4.3e-04); spread ×0.998; KS D 0.006, p 1; AD p ≥ 0.25 |

Reference: the first 10,000 particles of
`gpu_cartesian_collisional_tracing_particle_data.csv` (sha256
`648d7f799255`), upstream firm3d's GPU examples on NERSC Perlmutter (NVIDIA
A100 80 GB, FIRM3D_GPU_BENCHMARK=1, 100,000 alphas), firm3d branch
full-orbit at 15b55288, each traced in double and in single precision
(collisional examples in double only).
<!-- /make_plots:reference -->

Upstream's data are not in this repository, so only the maintainer can
regenerate this comparison; `references/perlmutter-a100.yaml` says
which run it is.
