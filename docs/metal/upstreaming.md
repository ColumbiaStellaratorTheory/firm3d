# Upstreaming the Metal backend

This fork is about 170 commits ahead of upstream firm3d
(`ColumbiaStellaratorTheory/firm3d`). Sent as one pull request it would be
about 30,000 lines, which no one can review. This page lists the pieces it
splits into, in the order they can go: fixes that help every backend first,
then the Metal backend one feature at a time. Each one should build, pass
upstream's CI, and make sense without the ones after it. The commits named are
where each piece starts. Only the first two have been checked against
upstream's master.

## Fixes that help every backend

These touch no Metal code and fix things CUDA and CPU users meet too.

1. **Float32 loss classification**: open as
   [upstream #101](https://github.com/ColumbiaStellaratorTheory/firm3d/pull/101).
   Single-precision survivors land one ulp below `tmax` and were counted as
   lost. As of 2026-12-05 it is approved by the bots, CI is green, and it
   merges cleanly. No maintainer has reviewed it since it opened on
   2026-10-27.
2. **The field table built in blocks** (`ccdc8daa`): `boozer_interpolant`
   evaluated the field at every grid point at once, 13.4 GB at 64^3 cells.
   It now evaluates blocks of 2^17 points and gives byte-identical tables for
   every grid the benchmark suite builds. Prepared as the local branch
   `upstream/table-blocks`: one commit on upstream's master, which applies
   cleanly.
3. **Collision step size** (`e3420357`): with `ode_solver="boost"`, a
   collisional trace never grew its step from the first, because the solver
   reported the step just taken instead of the next one it proposed. Such
   traces took about 100 times the steps of `dormand_prince` ones. Comes
   with `tests/field/test_collision_step_size.py`.
4. **No-K fields on the GPU** (`45347364`, Python only): tables for `nok`
   fields, with K and its derivatives tabulated as zeros. The finite-beta
   equations with K = 0 are the no-K equations, so this holds for CUDA and
   Metal alike. Its tests are Metal ones, so upstream needs a CUDA or
   table-level test of its own.
5. **A CPU tracer for Cartesian collisions** (`466ac9cd`, `d274eaed`,
   `4a1c3a8c`): `firm3d.field.cartesian_collisions`, the reference the GPU
   Cartesian collisional kernels lacked upstream. Comes with
   `tests/field/test_cartesian_collisions.py`.
6. **MPI hand-out** (`f5a7b01b`, with the CI fix `1db487fe`): the CPU tracers
   hand particles to MPI ranks one at a time instead of in fixed blocks, so
   ranks finish together, with bit-identical results. Comes with
   `tests/field/test_parallel_particle_map.py`. It changes the Cartesian
   collisional tracer as well, so it follows piece 5.

## The Metal backend, a feature at a time

The kernel file and the wrapper are about 1,800 lines each. Each of the
pieces below adds the kernels for one family of fields, with that family's
bindings, dispatch in `firm3d.catapult` and tests.

1. **Boozer tracing, collisionless** (`79900953`, then `eb957f71` for the
   in-place table and `b05c4071` for the review fixes): the CMake build (the
   embedded shader, compiled at runtime, so no Metal toolchain is needed),
   `metal_wrapper.mm`, the Boozer kernels, `firm3dpp.gpu_backend` and
   `metal_sources_sha256`, the Boozer half of `tests/field/test_metal.py`,
   and `install/macOS/install_firm3d_metal.sh`. Vacuum and finite-beta
   fields. This is the piece that decides whether upstream wants the backend
   at all, so it should come first and stay small.
2. **No-K fields**: the Metal tests of `45347364`.
3. **Cartesian fields** (`8e1ba12d`).
4. **Shear Alfvén waves** (`c97bf150`).
5. **Collisions**: Boozer (`39f83272`), then Cartesian (`8708a8a3`), then
   dispatch sized by predicted cost (`978d33b6`), with
   `tests/field/test_metal_collisions.py` and `docs/metal/collisions.md`.
6. **macOS CI**: `.github/workflows/metal.yml` and `wheels.yml`, once the
   fork's runs show what a hosted runner can do (see below).

## What stays in the fork

- **The benchmark suite** (`benchmarks/`, `tests/benchmarks/`): about 10,000
  lines of tooling and filed results that measure one Mac against another,
  and it compares with CUDA data that are not ours to publish. Link to it
  from upstream's docs rather than merging it.
- **The fork's checks** (`check.yml`, `pyrightconfig.json`,
  `.markdownlint-cli2.jsonc`): upstream has its own conventions.

## Before sending the backend

- **Testing.** Upstream's CI cannot test Metal. If `metal.yml` shows that
  hosted macOS runners expose a usable Metal device, piece 6 can give
  upstream a Metal job. If they do not, each Metal pull request needs test
  output from a real Mac in its description.
- **Drift.** The Metal kernels are a separate copy of the CUDA ones. A change
  upstream makes to a CUDA kernel will not reach the Metal copy by itself.
  `docs/metal/cuda_parity.md` describes the regression test against CUDA
  and how to make it stronger. Ask upstream whether CUDA kernel changes
  should name the Metal kernel to update.
