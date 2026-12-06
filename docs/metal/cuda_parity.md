# Keeping the Metal kernels in step with CUDA

The Metal kernels (`src/firm3dpp/metal_kernel.metal`) are a port of upstream's
CUDA ones (`src/firm3dpp/cuda_kernel.cu`), kept as a separate copy. A change
upstream makes to one CUDA kernel, or one this fork makes to a Metal kernel,
can leave the two computing different things. The two are never run on the
same machine, so this page records what is compared with what.

## What the repository has

- **Published CUDA numbers.** The benchmark pages
  (`benchmarks/suite/upstream-*/README.md`) quote one run of upstream's GPU
  examples on NERSC Perlmutter (A100, firm3d branch `full-orbit` at
  `15b55288`, 100,000 alphas): loss fractions for the vacuum, finite-beta,
  SAW and no-K SAW examples, and for the collisional example in double
  precision.
- **CUDA per-particle data, off the repository.** That run's per-particle
  CSVs live on the maintainer's machine
  (`benchmarks/references/perlmutter-a100.yaml`), as they are not ours to
  publish. `make_plots.py` compares each Metal and CPU run with them, marker
  by marker for losses and in distribution for collisions, where they are
  present; elsewhere it keeps the comparison last written.
  `tests/benchmarks/test_reference_data.py` checks, where they are present,
  that the benchmarks sample the CUDA run's particles.
- **Upstream's CUDA tests** (`tests/field/test_gpu.py`,
  `test_gpu_collisions.py`) run on CUDA only. `tests/field/test_metal.py` and
  `test_metal_collisions.py` port them to Metal: they check the Metal kernels
  against the CPU tracer, not against CUDA.

## The regression test

`tests/benchmarks/test_metal_cuda_reference.py` traces the first 10,000 of
the CUDA run's vacuum-example particles on Metal, as the
`upstream-boozer-vacuum` benchmark does, and checks their loss fraction
against the CUDA run's published one (`tests/benchmarks/cuda_reference.yaml`)
in single and in double precision. The band is four standard deviations of
the difference expected between two tracers that agree: the subset's
sampling scatter about the full run, plus the net of the fates that roundoff
flips (7.5% of particles between CUDA's own double and single traces). At
10,000 particles that is about ±1.6 percentage points on 10.4%, so the test
catches a fault that moves losses by about 15% of themselves, not a subtle
one. It takes about 10 s on an M4.

It skips without the Metal backend, by the same check as `test_metal.py`, so
it runs on a Mac and in `.github/workflows/metal.yml` where the runner has a
Metal device, and skips in the Linux checks. It also checks that the
benchmark's config is still the CUDA run's workload, so that a change to the
suite cannot silently compare different things.

## A fuller reference

The published numbers cover losses in one field. To compare collisions, the
other fields, and particle by particle, the test needs per-particle CUDA data
it may commit. Data from a CUDA run of our own would be ours to publish:

1. On a CUDA machine (Perlmutter, or any NVIDIA GPU), build this fork with
   CUDA (the build picks CUDA when it finds `nvcc`), and record the commit.
2. For each `upstream-*` benchmark, trace its validation ensemble with
   `firm3d.catapult.tracing` (the same calls as the Metal legs in
   `benchmarks/tooling/legs/metal_*.py`, which run CUDA on a CUDA build) and
   write the CSV `reference_runs.py` reads: start states, end states, and,
   for collisional runs, end speeds. 1,000 to 10,000 particles per benchmark
   keep each file under a megabyte.
3. File them under `tests/data/cuda/` with a reference YAML naming the
   machine, commit and precision, like `benchmarks/references/`.
4. Extend the test to read them: losses compared marker by marker (the
   fates-differ statistics of `benchmarks/tooling/analysis/physics_check.py`), collisions
   in distribution (`benchmarks/tooling/analysis/collision_stats.py`), each
   against the CUDA-double-versus-CUDA-single disagreement as its scale.

Repeating steps 1 to 3 whenever `cuda_kernel.cu` changes upstream would also
catch drift from that side, which the frozen numbers here cannot.
