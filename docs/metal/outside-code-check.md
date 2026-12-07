# Plan: checking the loss benchmarks against a code other than FIRM3D

Every physics comparison in the benchmark suite sets FIRM3D against
FIRM3D: the MPI CPU tracer against the Metal GPU port, or against
upstream's CUDA port. All three share the Boozer spectrum from
booz_xform, `BoozerRadialInterpolant`'s radial splines, the vacuum
guiding-centre equations in Boozer coordinates, the tricubic
interpolation scheme and the Dormand–Prince integrator. An error in any
of them is common to every trace and invisible to the suite. The
[loss-convergence study](../../benchmarks/studies/loss-convergence/README.md)
separates the numerical error sources *inside* FIRM3D. This page plans
the check from *outside*: the same equilibrium, markers, loss
definition and tracing time, traced by an independent code.

This page is the plan; the
[outside-code study](../../benchmarks/studies/outside-code/README.md)
carries it out, and records how each code was built and run. Install
routes and input formats below are as the codes documented them as of
2026; check each against the code's current manual before starting.

## What any comparison needs

1. **The same equilibrium.** Ideally the outside code reads the VMEC
   `wout` file itself, so that the check also covers the Boozer
   transform and its truncation. **The repository has no `wout` file
   of the equilibrium alpha-loss-wistell-a traces.**
   - `examples/inputs/boozmn_aten_rescaled.nc`, the booz_xform output
     the benchmark reads, is the aspect-6.7 Wistell-A: R₀₀ = 10.37 m,
     51 VMEC surfaces, G = +70.5 T m, ι from 1.04 to 1.18, edge flux
     34.5 Wb.
   - `examples/inputs/wout_aten_rescaled.nc` is a different
     equilibrium: the free-boundary VMEC run of the coil set
     `coils.curves_22_7_21` (its `input_extension` is
     `coils22_7_21_scaledCurrents`), with aspect 8.0, R = 13.6 m,
     201 surfaces, G = −102 T m, ι ≈ −1.24 (almost shearless) and edge
     flux −41.9 Wb. It was added on 2026-04-15 as the Cartesian
     benchmarks' `wout_vmec.nc` and renamed ten days later. The
     upstream-boozer-collisional and Cartesian benchmarks trace it.
   - So an outside code can trace the benchmark's own field only from
     the `boozmn` file (SIMPLE reads it as a Boozer chartmap, which
     shares booz_xform's harmonics but none of FIRM3D's code), or from
     the original `wout` file, if it is found. A code that needs a
     `wout` file (ASCOT5's `vmec_sts`) checks FIRM3D on the coil
     equilibrium instead, with FIRM3D running booz_xform on that same
     `wout` file. The
     [outside-code study](../../benchmarks/studies/outside-code/README.md)
     does both.
   - ARIES-CS (upstream-boozer-vacuum) has only `boozmn` files here.
2. **The same markers.** The benchmarks' markers are seeded and
   reproducible: `tooling.common.sample_ensemble` gives the first n
   of `alpha-loss-wistell-a`'s ensemble (seed 42) as Boozer
   (s, θ_B, ζ_B) and v‖ at 3.52 MeV. Export them once to CSV with
   the energy and pitch v‖/v. A code that starts in VMEC or
   cylindrical coordinates needs the Boozer-to-VMEC angle map, which
   the `boozmn` file holds (booz_xform's ν and the θ shift); a code
   that starts in (R, φ, Z) needs the `wout` file's Fourier series
   on top.
3. **The same loss definition.** FIRM3D loses a marker when it
   crosses s = 1 (the last closed flux surface). A code with a wall
   must use the last closed flux surface as its wall.
4. **The same physics.** Collisionless guiding centres of the pinned
   alpha (mass 6.644657345e-27 kg, charge 2e, 3.52 MeV), vacuum
   field, tmax 10 ms, as the validation leg.
5. **A statistical comparison, not orbit by orbit.** Two codes with
   different field representations and integrators agree on no
   individual chaotic orbit beyond a few transits. Compare the
   loss-fraction curve with its binomial band, the loss-time
   distribution (two-sample Kolmogorov–Smirnov), and the lost markers'
   exit positions. Prompt losses (lost within about 0.1 ms, before
   the orbits decorrelate) can be compared marker by marker as well.
   With about 45 of 5,000 markers lost by 10 ms, only differences
   of 30% or more are detectable. The loss-convergence study found
   that FIRM3D's own loss count moves by 1–2% of ~630 (50,000
   markers) under a float32-roundoff nudge of the starts, so an
   outside code that agrees within about 3% agrees as well as
   FIRM3D agrees with itself. 100,000 markers (about 1,250 lost)
   resolve a difference of about 8% between two independent codes
   (whose fates are unpaired): about four minutes on the Metal GPU,
   and whatever the outside code needs.

## Candidates

| Code | Field from | Coordinates and integrator | Loss | Install on macOS | Effort |
| --- | --- | --- | --- | --- | --- |
| SIMPLE | VMEC `wout` directly | guiding centre in canonical flux coordinates, symplectic (float64) | crossing s = 1 | CMake + gfortran + netCDF-Fortran (Homebrew), Python wrapper | 1–2 days |
| ASCOT5 | 3D (R, φ, Z) spline grid, built from `wout` | guiding centre or full orbit, cylindrical, RK45 / Cash–Karp | wall hit (a last-closed-flux-surface wall) | C + HDF5 + OpenMP (Homebrew gcc or libomp), a5py for input | 3–5 days |
| BEAMS3D (STELLOPT) | (R, φ, Z) grid from `wout` (or coils + mgrid) | guiding centre, cylindrical, LSODE/RK | VMEC boundary or wall | full STELLOPT build: gfortran, MPI, netCDF, HDF5, LAPACK/ScaLAPACK | 3–5 days |

### SIMPLE

Symplectic Integration Methods for Particle Loss Estimation
(Albert, Kasilov and Kernbichler, TU Graz; open source on GitHub,
itpplasma/SIMPLE). It was built for exactly this question: the
collisionless loss fraction of fusion alphas from a VMEC
equilibrium of a stellarator, in the reactor-scaled configurations
the stellarator-optimisation literature uses. It reads the `wout`
file, builds its own canonical flux coordinates, and integrates the
guiding-centre equations with symplectic schemes in double precision,
none of which FIRM3D shares.

- **Comparison:** a `simple.in` namelist with the `wout` file,
  `ntestpart` = 5,000, `trace_time` = 1e-2 s, alpha mass, charge and
  energy as above, the loss classification at s = 1, and the markers
  read from a start file rather than sampled (its `startmode`),
  converted to the coordinates SIMPLE starts in. It writes the
  confined fraction against time, and per marker the loss time.
- **Install:** `brew install gcc netcdf-fortran cmake`, clone, CMake
  build. Everything is in Homebrew; no MPI is needed (OpenMP
  over markers).
- **Effort:** one to two days, most of it the marker export and the
  coordinate conversion (start coordinates and the pitch convention
  must be checked in SIMPLE's source).
- **Risk:** SIMPLE's default field is the full VMEC field, so a
  difference in losses may come from booz_xform's truncation (48
  modes per angle) rather than from FIRM3D. That is a finding in
  itself; a FIRM3D run from a less-truncated `boozmn` file would
  settle which.

### ASCOT5

ASCOT5 (Aalto University and VTT; open source, LGPL; C with a Python
front end, a5py). The most independent check: a cylindrical spline
field, a wall-based loss, and a full-orbit mode to test the
guiding-centre approximation itself.

- **Comparison:** a 3D stellarator field (`B_3DS` or `B_STS`) on an
  (R, φ, Z) grid, built from the `wout` file (a5py's preprocessing,
  or an external VMEC-to-grid tool), a wall mesh at the last closed
  flux surface, markers converted to (R, φ, Z) with pitch, end
  conditions of wall hit and tmax 10 ms. It writes per-marker end
  states and times to HDF5.
- **Install:** HDF5 and an OpenMP compiler from Homebrew (Apple
  clang has no OpenMP: Homebrew gcc, or clang with libomp), `make`,
  and `pip install` of a5py into a separate environment (not this
  repository's).
- **Effort:** three to five days: the field grid and wall from VMEC
  are the hard part, and their resolution is a new error source to
  converge.
- **Risk:** a wall at the last closed flux surface is not exactly the
  s = 1 criterion (grid interpolation of the boundary), and
  differences of a few per cent in prompt losses are to be expected
  from that alone.

### BEAMS3D

BEAMS3D (Lazerson; part of STELLOPT, open source, Fortran with MPI).
It has been used for energetic-particle losses in stellarator
studies, which makes published numbers a possible third reference.

- **Comparison:** like ASCOT5's: a cylindrical field from the `wout`
  file, markers in (R, φ, Z) with v‖ and μ, losses at the VMEC
  boundary.
- **Install:** the full STELLOPT build, with its many libraries
  (MPI, netCDF, HDF5, LAPACK, ScaLAPACK). Building STELLOPT on macOS
  is the most fragile of the three.
- **Effort:** three to five days, the build likely the larger part.

### Others considered

- **simsopt's tracing.** Not independent: FIRM3D grew out of it and
  shares its interpolants and integrator.
- **ESSOS, DESC.** JAX codes with guiding-centre tracing, installable
  with Python alone; their tracing modules are young, and whether
  they read a `boozmn` or `wout` file for a loss study has to be
  checked. A cheap second opinion if SIMPLE stalls.
- **ORBIT, VENUS-LEVIS, LOCUST.** Not openly available or not built
  for stellarators.

## Recommendation

Start with **SIMPLE** on Wistell-A, from the benchmark's own
`boozmn_aten_rescaled.nc` as a Boozer chartmap (not from
`wout_aten_rescaled.nc`, a different equilibrium: see above): it
answers exactly the question the loss benchmarks ask, shares nothing
with FIRM3D's code, and builds with no installs.
Trace the first 5,000 markers of the benchmark's ensemble for 10 ms
and compare loss fractions and loss-time distributions with the CPU
and Metal runs; then 100,000 markers to resolve 10% differences.
Treat ASCOT5 as the second step only if SIMPLE and FIRM3D disagree
beyond the statistics and the Boozer truncation does not explain it:
its full-orbit mode then tells whether the guiding-centre equations
themselves are the difference.
