# Coulomb collisions on the Metal backend

Status: design approved 2026-12-01; the float32 measurement (below), the
Boozer kernel and wrapper, the tests, and the benchmark kind
(`benchmarks/suite/upstream-boozer-collisional/config.yaml`) done the same day.
Cartesian collisions followed on 2026-12-03, reusing everything here: as
in CUDA, a collisional Cartesian table carries an eighth column, the flux
label the background profiles are read at, and the kick takes |B| as the
norm of the field's interpolated components and s from that column, both
at the accepted step's point. Upstream's three Cartesian collision tests
are ported (`tests/field/test_metal_collisions.py`), the cross-coordinate
relaxation check included. Neither firm3d nor simsopt has a CPU tracer for
Cartesian collisions, so that check, Boozer against Cartesian on the same
alphas, is the CPU-side reference.

## What upstream does

The CUDA collisional kernels (`src/firm3dpp/cuda_kernel.cu`, the
`*Coll` RHS ids) trace the guiding-centre orbit as the collisionless ones do,
then after every accepted step apply a stochastic kick to the speed v and
pitch xi = v_par / v (`collision_kick`):

- coefficients for drag, parallel diffusion and pitch-angle scattering
  against thermal backgrounds (`compute_collision_coefficients_core` in
  `src/firm3dpp/collisions.h`), with a Coulomb logarithm and Debye length
  from the background profiles;
- one Milstein step of (v, xi), as in ASCOT5's `mccc_gc_milstein.c`
  (`milstein_collision_step`), sub-cycled when the collision rates are fast
  compared with the orbit step (`collision_substeps`);
- Gaussian increments from Philox4x32-10, one stream per particle,
  `curand_init(seed, particle index, 0)`;
- a reflecting speed boundary at a tenth of the coldest background's thermal
  speed, and mirroring of xi at +-1;
- the final step clipped to land exactly on tmax, as the CPU tracer
  (`solve_sde`) does, so both apply the kick over the same window.

The kick always runs in double, whatever precision the orbit is traced in:
"the coefficients span many orders of magnitude in v". Upstream's GPU
collisions have no single-precision path at all. Metal has no FP64.

## Precision

Float32 breaks in two specific places, neither fundamental.

**Under- and overflow of SI constant combinations.** q_a^2 q_b^2 is about
7e-76 and q_b^2 about 3e-38, at or below float32's smallest normal number
(1.2e-38). The host therefore precomputes every species' constant
combinations in double and passes them in rounded once:
q_a^2 q_b^2 / (4 pi eps0^2 m_a^2) (about 0.015 for alphas on deuterium),
q_b^2 / eps0 for the Debye length, |q_a q_b| / (4 pi eps0 m_r) and
hbar / (2 m_r) for the impact parameters, and m_a / T_b scalings. Everything
the kernel then forms lies well inside float32's range: Gamma about 3e19
m^3/s^4, D_par about 1e12 m^2/s^3, nu_D about 0.03 /s for the benchmark's
alphas.

**Accumulation of the kick in v.** Per 0.5 us orbit step the kick moves v
by about 800 m/s of diffusion and 16 m/s of drag, against float32's spacing
of 1 m/s at v = 1.3e7 m/s. How the increment is added decides whether the
rounding averages out (see the measurement below): the kernel sums each
increment first, then adds it to the state once.

## Measurement (2026-12-01)

`collisions_float32.py`, in this folder, ports the kick to numpy in double
and in float32 with the precomputed constants. The double port matches
`firm3dpp.compute_collision_coefficients` to 4.9e-7 relative, which is the
C++'s linear interpolation of the profiles. Both are driven by the same
Gaussian increments through 20,000 steps of 0.5 us, which is 10 ms. The
10,000 alphas are frozen at birth surfaces uniform in s from 0 to 0.95, in
the backgrounds of the benchmark below. No step needs sub-cycling. Run
from the repository root, it takes 45 s.

The float32 coefficients themselves are good. Median relative errors are
2e-6 (D_par), 2e-5 (dD_par/dv), 1e-7 (nu_D) and 2e-6 (K). The worst case
is 3e-4 for K, where the drag and diffusion parts of K partly cancel.
Substituted one at a time into the double trace, they move v by 5e-8 of
v0 over 10 ms.

The float32 step is what matters. In 10 ms the alphas slow by 7.6% on
average, and the speed spreads by 1.0% of v0 about its mean on each birth
surface (5.6% across all surfaces, mostly from the slowing differing
between them). Against that:

| float32 kick | v: rms drift / v0 | v: mean bias / v0 | xi: rms drift |
| --- | --- | --- | --- |
| summed term by term, as `collisions.h` writes it | 1.5e-4 | +2.6e-6 | 3.4e-4 |
| increment summed first, then added | 3.0e-6 | -5.5e-9 | 1.8e-6 |

Term by term, the drift grows linearly in time, with a sign of its own
for each particle. A float32 v always lies on its own grid (1 m/s here).
The drag increment K h is nearly constant for a given particle, so
`v + K h` rounds the same way every step: about 0.3 m/s rms per step,
summed over 20,000 steps. The diffusion term, added afterwards, can't
undo that. Summed first, the increment is dominated by the random
diffusion term, so its rounding is random too. What is left is a random
walk of 0.4 m/s per step: the floor set by storing the state in float32.
A double trace whose state is rounded to float32 after every step drifts
by the same amount.

So float32 suffices, with the increments summed first. The leftover 3e-6
of v0 is 3e-4 of the diffusion being resolved, and 1.8e-6 in xi against a
spread of 0.58. Double-single arithmetic isn't needed at this step size.
Carrying v as two floats (compensated summation) does remove even the
floor; tested, it leaves only the 0.4 m/s from rounding v0 at birth. It
stays in reserve for regimes where the diffusion per step falls below
float32's spacing: increment-first then loses its random rounding, and the
term-by-term failure returns. A run with only drag in it is one such case.

In the kernel, the state between kicks is (s, theta, zeta, v_par) plus mu,
not v. Each kick reconstructs v from v_par, mu and |B|, and writes back
v_par and mu. That reconstruction already moves v off its float32 grid,
so the frozen-orbit measurement above is the worst case. Still, a Metal
test should compare the kick against a double replay of the same
increments at fixed |B|.

## Kernel work

- Philox4x32-10 in MSL: integer multiply-high and xor rounds, the counter
  per particle in device memory so that a trace split across dispatches
  stays bitwise identical to an unsplit one (as the collisionless kernel
  guarantees today).
- Gaussian pairs by Box-Muller in float32.
- erf: Metal's standard library has none. Below x = 1, erf and the
  Chandrasekhar G come from their Taylor series, which spares G the
  cancellation of its definition (a factor 40 for alphas against thermal
  electrons); above, erf = 1 - erfc with Numerical Recipes' Chebyshev erfc.
  Accurate to 2e-7 (erf) and 3e-7 (G) relative.
- |B| at the step end from the last stage's interpolants, whose point is the
  accepted state; the kick in one thread per particle after `adjust_time`
  accepts a step; tmax landed on exactly (t snaps to tmax on the step sized
  for it, whatever the float32 rounding of t + dt); stage 0 re-evaluated
  every step, since the kick invalidates the first-same-as-last derivative.
- Backgrounds as a small buffer: per species, the precomputed constants and
  n(s), T(s) on a uniform s grid with linear interpolation.
- `trace_boozer` specialised on a function constant, as CUDA instantiates
  separate collisional kernels: the collisionless pipeline compiles with the
  kick eliminated, so collisions cost the existing benchmarks nothing.

CUDA's random streams are not reproduced bit for bit: the orbits are chaotic,
so particle-by-particle agreement is not expected even from identical
increments, and every comparison below is statistical.

## Benchmark: a statistical kind

Workload: upstream's `examples/gpu_boozer_collisional_tracing` unchanged:
ATEN rescaled vacuum, resolution 15, tol 1e-6, alphas traced for 10 ms
against deuterium, tritium (each half of n_e) and electrons, n_e = 1e20
m^-3 (1 - s^5), T = 11.5 keV (1 - s), positions sampled from the D-T
reactivity with `np.random.seed(8)`, rng_seed 0. Timing: the CPU collisional
tracer (`trace_particles_boozer_with_collisions`, MPI ranks) against Metal,
as for the loss benchmarks.

Losses carry no signal here: upstream's Perlmutter run loses 0.033% of
100,000 alphas, about 3 in 10,000. The physics comparison is between
distributions at tmax instead:

- speed v (slowing down and diffusion), pitch xi, flux label s;
- for each pair of traces, two-sample Kolmogorov-Smirnov and
  Anderson-Darling statistics with p-values, and the shift in mean and in
  spread as effect sizes. Every trace starts from the same alphas, so the
  mean shift is taken alpha by alpha (paired), which removes the spread
  set by where they start and resolves shifts far below it;
- pairs: CPU vs Metal; Metal vs the Perlmutter CUDA double run
  (`gpu_boozer_collisional_tracing_particle_data.csv`, first 10,000:
  `v_end`, `vpar_end`, `s_end`); CPU vs CUDA as the floor between two
  double-precision tracers.

As for the loss benchmarks, the tooling measures; nothing passes or fails.
With 10,000 particles a side, KS resolves distribution shifts of about 2%;
the alphas slow by about 4% in 10 ms (mean v / v0 0.960 in upstream's CUDA
run, born mostly near the hot core). A 100 ms leg (upstream's
non-benchmark default) can follow for more signal.

Measured 2026-12-01
(`benchmarks/suite/upstream-boozer-collisional/README.md`): the paired shift
resolves a CPU-vs-GPU speed gap of 5.8e-4 v0, with Metal on
CUDA's side, and its cause is the orbit integrator at tol 1e-6, not the
collision kick. Without collisions, 1,000 alphas over 10 ms lose energy:
mean v / v0 − 1 of −4.2e-3 (CPU) and −4.9e-3 (Metal), the paired CPU-Metal
difference 6.3e-4 ± 2.6e-4, the whole collisional gap. At tol 1e-8 (CPU)
and 1e-7 (Metal) the loss falls to −5.8e-5 and −2.0e-5. With collisions,
the CPU slows the alphas by 3.92% at 1e-6 and 3.55% at 1e-8: about a tenth
of the 4% above, CUDA's included, is integration error. Comparing the
collision operators themselves needs tolerances at which the orbits
conserve energy; at upstream's 1e-6 the benchmark measures the workload
as upstream runs it.
`benchmarks/suite/upstream-boozer-collisional-tight/README.md` does the former
(2026-12-02): CPU at 1e-8 and Metal at 1e-7 agree in speed to
−6.4e-5 v0 (interval straddling zero) on 10,000 alphas, both slowing them
by 3.51%, against 3.97% in upstream's CUDA run at 1e-6.

## Known limit: dispatch length in very collisional plasmas

The host sizes each trace dispatch from the last one's GPU time, aiming at
50 ms, so that macOS never kills a long command buffer while the display
is on. A collisional step's cost is not steady, though: the kick sub-steps
in proportion to the step size (up to 10,000 times), and the step size
grows up to fivefold per step from its start at 1/1000 of its maximum. In
fusion-relevant plasmas this is harmless; in very dense, cold ones it is
not. Longest dispatch, 4,000 alphas for 0.1 ms on an M4 (2026-12-02):

| Plasma | Longest dispatch |
| --- | --- |
| upstream's example, n_e 1e20 m^-3, 11.5 keV | 16 ms |
| n_e 1e22 m^-3, 1 keV | 74 ms |
| n_e 1e23 m^-3, 100 eV | 844 ms |

At 1e23 m^-3, 100 eV, one step over all particles takes 0.64 s, and that
grows with the particle count (the GPU runs only some 85 blocks of 8 at
once), so 100,000 alphas there would take seconds per dispatch, long
enough for macOS to kill it. Two host-side fixes were tried and measured,
and neither is in the code:

- Running the blocks in groups when a single step overruns, halving the
  groups until that stops helping: the longest dispatch fell only to
  802 ms (the first, 8-step dispatch is the long one) and total GPU time
  doubled, as every group waits on its own slowest particle.
- Starting collisional traces with 1-step dispatches over groups of 128
  blocks, regrowing them, and splitting in proportion to a 0.2 s cap: the
  ramp-up of the step size makes the early, cheap steps a poor guide, the
  controller grew to 4 steps over all blocks, and the longest dispatch
  rose to 1.3 s.

A fix needs the host to predict a step's cost (from the particles' step
sizes and the collision frequencies) rather than react to the last
dispatch's, or the kick's sub-steps to be bounded per dispatch. Until
then, very collisional plasmas with large ensembles should be traced
with the display off, or in smaller batches.

## Tests

Port upstream's statistical GPU collision tests
(`tests/field/test_gpu_collisions.py`) to Metal: zero density reproduces the
collisionless path; collisions isotropise the pitch; CPU and GPU agree at
tmax (the endpoint-window regression); electron drag slows without
scattering the pitch. Add Philox known-answer vectors (Salmon et al. 2011,
Random123), erf accuracy against `scipy.special.erf`, and the kick at fixed
|B| against a double replay of the same increments (the measurement
above).

## Order and effort

1. The float32 measurement (about half a day). Done 2026-12-01. Checkpoint.
2. Kernel and wrapper (one to two days). Boozer done 2026-12-01.
3. Tests (about a day). Done 2026-12-01: `tests/field/test_metal_collisions.py`.
4. The benchmark kind (about a day). Done 2026-12-01: the `collisions` kind
   in `benchmarks/tooling/kinds.py`,
   `benchmarks/tooling/analysis/collision_stats.py`, and the page
   `benchmarks/suite/upstream-boozer-collisional/README.md`.
