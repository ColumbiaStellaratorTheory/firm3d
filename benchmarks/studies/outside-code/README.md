# Study: FIRM3D's alpha losses against codes other than FIRM3D

[← All benchmarks](../../README.md)

**Question.** Every comparison in the suite sets FIRM3D against
FIRM3D: the MPI CPU tracer, the Metal GPU, upstream's CUDA port. They
share the Boozer spectrum, its radial splines, the guiding-centre
equations, the interpolation and the integrator, so an error in any of
them is common to every trace and invisible to the suite (the
[loss-convergence study](../loss-convergence/README.md) separates the
error sources *inside* FIRM3D). Does a code that shares none of
FIRM3D's code lose the same markers, at the same rate, from the same
places, when it traces the same markers in the same field to the same
loss surface (s = 1) for the same time? The plan is
[docs/metal/outside-code-check.md](../../../docs/metal/outside-code-check.md).

**Status (2026-12-07): SIMPLE agrees with FIRM3D on both cases; ASCOT5
is unresolved.** Results below; the full tables are in
[`results/2026-12-06_Mac16-1_M4-10gpu/summary.md`](results/2026-12-06_Mac16-1_M4-10gpu/summary.md).

## Results (M4 MacBook Pro, 2026-12-06)

**Case wistell-a** (alpha-loss-wistell-a's 5,000 markers, 10 ms, FIRM3D's
traces from the suite run of 2026-12-06): every trace loses 43 markers
(0.86%, exact 95% interval 0.62–1.16%).

| b against a | Only a / only b | Change in lost (95%) | KS p of loss times |
| --- | --- | --- | --- |
| FIRM3D Metal vs FIRM3D CPU | 3 / 3 | +0% (−11% to +12%) | 0.94 |
| SIMPLE symplectic vs FIRM3D CPU | 6 / 6 | +0% (−15% to +18%) | 0.8 |
| SIMPLE RK45 vs FIRM3D CPU | 5 / 5 | +0% (−14% to +16%) | 0.99 |

- No code loses any of the 152 markers that start at s < 0.01, so the
  codes' different continuation of the field to the axis, where SIMPLE's
  |B| at the starts differs from FIRM3D's by up to 1e-2, changes no loss.
  For s ≥ 0.05 the two agree to 7e-6 rms.
- SIMPLE's RK45 loss times of the prompt losses match FIRM3D CPU's to
  0.1% (median ratio 1.001). Symplectic Euler at its default step runs
  about 1% late and flips three prompt fates the other traces agree on.

**Case coil-wout** (the coil free-boundary `wout`, 5,000 markers, 10 ms):
FIRM3D CPU, FIRM3D Metal, SIMPLE symplectic and SIMPLE RK45 all lose the
same single marker. With one loss this case resolves no loss statistics;
it checks the fields and that no code loses markers the others keep.
SIMPLE, reading the `wout` itself, matches FIRM3D's |B| at the starts to
2e-6 rms for s ≥ 0.05.

**ASCOT5: unresolved.** It builds against Homebrew HDF5 2.3.0 and its
100-marker pilot on the coil-wout case runs with no aborts, but it loses
marker 9 at 0.23 ms, which FIRM3D (both legs) and SIMPLE keep for the
full 10 ms; FIRM3D's orbit of it reaches at most s = 0.905. The starts
agree (ρ² against s to 2.5e-4 rms) and both codes trace the field with
the same pitch convention. ASCOT5's |B| at the starts is off by 6.6e-5
rms, about 30 times SIMPLE's, which fits its field grid (100 × 100 × 90,
about 9 cm cells); a pilot on a finer grid would test that. Until then
no 5,000-marker ASCOT5 run is made or compared.

## Which field: the benchmark's `boozmn` file, not the `wout` file

The repository's `examples/inputs/wout_aten_rescaled.nc` is **not** the
equilibrium alpha-loss-wistell-a traces, though the plan assumed so:

| | `boozmn_aten_rescaled.nc` (the benchmark's) | `wout_aten_rescaled.nc` |
| --- | --- | --- |
| What | Wistell-A, rescaled | free-boundary VMEC of the coils `coils.curves_22_7_21` |
| Major radius R₀₀ | 10.37 m | 13.67 m |
| Aspect ratio | 6.72 | 8.00 |
| VMEC surfaces | 51 | 201 |
| G (Boozer) | +70.5 T m | −102.2 T m (`bvco`) |
| ι | 1.04 to 1.18 | −1.239 to −1.245 |
| Edge toroidal flux | 34.5 Wb | −41.9 Wb |

The `wout` file was added on 2026-04-15 for the Cartesian benchmarks
(as `wout_vmec.nc`) and renamed ten days later. So the study has two
cases:

- **wistell-a** (this page's results): the benchmark's own field. SIMPLE
  reads the `boozmn` file as a Boozer chartmap, written by SIMPLE's own
  converter. It shares booz_xform's harmonics with FIRM3D, and so not
  their truncation, but none of FIRM3D's code: its own radial and angular
  splines (order 5), its own near-axis continuation, its own guiding-centre
  equations and integrators.
- **coil-wout** (planned): FIRM3D running booz_xform on the coil
  equilibrium's `wout` file, against SIMPLE and ASCOT5 reading that
  same `wout` file. A check of FIRM3D on another device, and the only
  case ASCOT5 can take, as its `vmec_sts` field needs a `wout` file.

## Coordinates and signs

A marker of FIRM3D's, (s, θ_B, ζ_B, v‖), starts in SIMPLE (`startmode`
2, the chartmap's reference coordinates) as the row
(ρ = √s, θ_B, ζ_B, v/v₀ = 1, λ = v‖/v), unchanged. That holds
because the two codes put every Boozer point at the same place, with
the field pointing the same way, which the tests check on the
Wistell-A file (`tests/benchmarks/test_outside_code.py`):

- **Geometry.** SIMPLE's converter sets R and Z from `rmnc_b` and
  `zmns_b` and the cylindrical angle to ζ_B + Σ `pmns_b`; FIRM3D's
  radial interpolant gives the same R and Z and φ = ζ_B − ν with
  ν = −Σ `pmns_b`. They agree to 1e-9 m on booz_xform's surfaces.
- **Field direction.** The chartmap's flux (`torflux` = −φ_b(edge)/2π
  = −5.495 T m²) is FIRM3D's ψ₀. FIRM3D's equations hold for the
  field of this geometry only if √g(s, θ, ζ)·B²/G = ψ₀, with √g the
  Jacobian in a right-handed frame: it is (median −5.496 against
  −5.495). So FIRM3D traces the physical field of the geometry, not
  its reversal (which by stellarator symmetry would lose markers at
  the same rate but not the same markers), and so does SIMPLE.
- **The particle.** SIMPLE takes the mass as n_d proton masses and the
  energy in eV, with its own constants (`src/util.F90`):
  n_d = 3.9725997 and 3.52 MeV give the benchmark's pinned alpha
  (6.644657345e-27 kg, 2e) exactly; v₀ = √(2E/m), non-relativistic,
  as in FIRM3D.
- **The loss.** SIMPLE loses a marker when its guiding centre crosses
  the chartmap's outer surface, ρ = 1 (`chart_boundary_kind = 'lcfs'`,
  exit code 1), with the crossing time located within the step;
  FIRM3D when it crosses s = 1.

Once SIMPLE runs, two further checks follow from its own output: the
|B| it interpolates at each start, from its perpendicular invariant
J⊥ = (1 − λ²)/B, against FIRM3D's (the field check in the report), and
the prompt losses marker by marker: a wrong field direction would lose
different markers promptly.

## Statistics: what about 45 losses can resolve

About 45 of the 5,000 markers are lost by 10 ms (43 on the CPU, 48 on
the GPU). One count of 45 has a 95% interval of about ±30% (1.96/√45),
so a loss fraction from 5,000 markers is known to ±30%. Two codes'
traces of chaotic orbits are not paired beyond the first transits, so
their difference is that of two independent counts: at 45 each, only a
difference of about 40% (1.96·√(2/45)) or more is significant. The
marker-by-marker interval (the suite's paired bootstrap) is narrower
where the fates do pair, as for most markers that are never near the
loss boundary. Prompt losses (before 1 ms), not yet chaotic, are
compared marker by marker and show a systematic difference (a
coordinate or field-direction error) in a handful of markers.
Resolving 10% between two codes needs about 100,000 markers (about 900
losses each, ±9%).

## Building and pinning SIMPLE

SIMPLE is built outside the repository (in a scratch folder, so these
steps must be repeated after a reboot):

```sh
git clone https://github.com/itpplasma/SIMPLE.git src/SIMPLE
git -C src/SIMPLE checkout c88ba9e2fdcd510477cf755258c057ad269466af   # v1.5.0-584
cmake -S src/SIMPLE -B simple-build -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Release -DENABLE_PYTHON_INTERFACE=OFF \
    -DCMAKE_Fortran_COMPILER=gfortran -DCMAKE_C_COMPILER=gcc-16 \
    -DCMAKE_CXX_COMPILER=g++-16
make -C simple-build -j4 simple.x
```

- Compilers: Homebrew GCC 16.2.0 (gfortran, gcc-16, g++-16), CMake
  4.5.1, BLAS/LAPACK from Apple Accelerate. No other install: SIMPLE
  reads NetCDF with fortio, a pure-Fortran library its CMake fetches.
- Dependencies fetched by CMake, pinned by commit in SIMPLE's own
  `CMakeLists.txt`: libneo 94f59c17, fortnum 23e36f8f, fortio 0d745aa9,
  fortplot 1645fa41, fortfem 449f409f.
- The binary built here: `simple.x`, SHA-256
  `24f4d889bb78dba7489b88731d6c5bd0a648afca6d85afe0dff44749a7592c76`;
  each filed run records the SHA-256 of the binary that ran it.
- The chartmap converter needs netCDF4, numpy and scipy, in a uv
  environment outside the repository:

  ```sh
  uv venv venv-simple --python 3.12
  uv run --no-project --python venv-simple/bin/python \
      --with netCDF4==1.7.2 --with numpy==2.2.6 --with scipy==1.15.3 \
      python src/SIMPLE/tools/booz_xform_to_boozer_chartmap.py \
      <repo>/examples/inputs/boozmn_aten_rescaled.nc wistell-a_50x48x96.nc
  ```

  It takes 3 s and 0.5 GB at the default grid (50 ρ × 48 θ × 96 ζ per
  period).

## Design

Every parameter is in [`config.yaml`](config.yaml): the SIMPLE commit,
the namelist settings shared by every run (Boozer integration
coordinates, `startmode` 2, every marker traced: `contr_pp` = −1e10,
no classification, collisionless), the chartmap grid, and each run's
integrator. The study sets what the case fixes (markers, time,
particle, field file) itself, and refuses a run's namelist that sets
them.

- **Markers.** The first n of alpha-loss-wistell-a's seeded ensemble,
  sampled from the benchmark's own 48³ field as its legs sample them;
  the export checks their SHA-256 against the one the loss-convergence
  study filed for the suite's runs, and files FIRM3D's |B| and
  (R, φ, Z) at each start.
- **FIRM3D's traces** are the suite's filed run of 2026-12-05 (CPU and
  GPU, 48³, tolerance 1e-6); a trace of n markers is compared on the
  first n.
- **SIMPLE's runs.** Symplectic Euler (SIMPLE's default, `integmode`
  1, 256 steps per 2πR₀ of path) and adaptive RK45 in Boozer
  coordinates (`integmode` 0, relative tolerance 1e-8), each first on
  100 markers to measure time and memory, then on 5,000.
- **Fates.** SIMPLE's exit codes: 0 traced to the end, 1 lost at
  ρ = 1. Markers it did not trace, failed to trace near the axis (code
  4, which SIMPLE counts as confined), or could not resolve (101–105)
  are counted and listed separately and left out of every comparison,
  never counted as confined.
- **Comparisons** (`tooling/outside/compare.py`): the loss fraction
  against time with exact 95% bands; the loss-time distributions
  (two-sample Kolmogorov–Smirnov); the starting s of the lost markers,
  and how many started at s < 0.01 (where FIRM3D extrapolates the
  m ≥ 1 harmonics of |B| linearly and SIMPLE's converter as ρ^m); and
  marker by marker, the suite's physics check (discordant fates,
  McNemar, the change in markers lost with a paired-bootstrap
  interval) and every prompt loss (before 1 ms) in either code.

## Running it

From `benchmarks/`, with `SIMPLE_BUILD` (the folder of `simple.x`),
`SIMPLE_SRC` (SIMPLE's checkout), `SIMPLE_PYTHON` (the `uv run` line
above, up to `python`) and `HEAVY` (the machine-lock wrapper) set:

```sh
OUT=studies/outside-code/results/$(date +%F)_<machine>
WORK=<scratch folder>
../.venv/bin/python -m tooling.outside.run plan \
    studies/outside-code/config.yaml "$OUT" "$WORK"   # every command still to run
# run each printed command in order; then
../.venv/bin/python -m tooling.outside.report studies/outside-code/config.yaml "$OUT"
```

`plan` lists only what `OUT` does not hold yet. The marker export
samples from the benchmark's field and each SIMPLE run is timed under
`/usr/bin/time -l`, both under the machine lock. `collect` files
`OUT/CASE/simple-RUN.json` (this config, the resolved namelist,
SIMPLE's commit, the binary's and chartmap's SHA-256, exit codes,
wall time and peak memory, the git commit and dirty flag) and
`simple-RUN.npz` (per marker: exit code, loss time, κ, J⊥, start and
end state). `report` writes `summary.md`, `summary.json` and `plots/`.
CI runs only the unit tests (`tests/benchmarks/test_outside_code.py`),
which need neither SIMPLE nor ASCOT5.

### The coil-wout case

[`coil-wout.yaml`](coil-wout.yaml) is the coil equilibrium as a loss
benchmark (alpha-loss-wistell-a's particle, sampling, 48³ field,
tolerance and 5,000 markers for 10 ms). FIRM3D traces it with the
suite's own legs, by hand, under the machine lock:

```sh
OUTB="$OUT/coil-wout"; mkdir -p "$OUTB"
$HEAVY crosscheck ../.venv/bin/python -m tooling.legs.metal_loss \
    studies/outside-code/coil-wout.yaml "$OUTB/metal.json"
$HEAVY crosscheck mpiexec -n 10 ../.venv/bin/python -m mpi4py \
    -m tooling.legs.cpu_loss studies/outside-code/coil-wout.yaml "$OUTB/cpu.json"
```

Their final states then become the case's `firm3d` traces in
`config.yaml`, with `simple_field: wout`: SIMPLE reads the `wout` file
itself, and each marker starts at the VMEC (s, θ_V) of FIRM3D's
(R, φ, Z) of its start, found by Newton's method on VMEC's own Fourier
series (`tooling/outside/vmec.py`; the run folder's
`start_inversion.json` gives the residual and the shift in s between
booz_xform's and VMEC's radial labels).

## ASCOT5 (coil-wout case only; pilot run, unresolved)

ASCOT5's VMEC route (a5py's `vmec_sts`) needs a `wout` file, so it can
check FIRM3D only on the coil equilibrium. Prepared, not yet built:

- Source: ascot4fusion/ascot5 `main` at 24be846a (tag 5.6.4), built in
  a copy of the clone (the build writes into the source tree) with
  `make ascot5_main libascot CC=gcc-16 MPI=0` and Homebrew HDF5 2.3.0's
  include and library folders in `FLAGS`. ASCOT5 calls only HDF5's
  long-standing API (H5LT, `H5Gcreate2`/`H5Dcreate2`, and the
  deprecated `H5Gget_objinfo`, which HDF5 2.3 still exports), so the
  2.x headers are not expected to break it; unverified until built.
- a5py: an editable install of the same copy in a scratch uv project
  (numpy, scipy, h5py, unyt, wurlitzer, xmlschema, netCDF4 1.7.2). At
  this commit `import a5py` fails until `libascot.so` is built
  (`_get_struct_class` is defined only inside the `try` that loads
  it), so nothing can be checked in Python before the C build.
- Field: `create_input("vmec_sts", wout, phimin=0, phimax=90, ...)`,
  one field period, ψ = VMEC's `phi` (negative here, decreasing
  outward). `psifill_factor` 1.02 puts ρ > 1 outside the last closed
  surface (it works for a negative flux too, as ρ² is a ratio);
  `psipad` slightly positive keeps the cubic ψ from overshooting the
  axis value (ascot5#248), and aborted markers are counted apart.
- Loss at ρ = 1: `ENDCOND_RHOLIM` 1, `ENDCOND_MAX_RHO` 1.0, no wall
  hits on a distant dummy wall, guiding centre, collisions off, 10 ms.
