# Profiling the Metal backend and its baselines, December 2026

Status: measured 2026-12-05 on the M4 MacBook (10-core GPU, 16 GB, macOS 27.2.1) from master 4eb78b18.
This is a profile only: nothing here changes the kernel or the benchmarks. Section 9 ranks the candidate
changes for Neil to choose from.

## 1. Summary

- **The kernel is latency-bound, not bandwidth-bound.** For cache-sized tables (the upstream examples,
  5–9 MB) the GPU requests 220–420 GB/s of table data, 2–3.5× the M4's 120 GB/s DRAM bandwidth, so the
  caches serve the requests. Throughput is about 13 resident SIMD-groups per core (an inference) divided by
  a per-step latency of about 14 µs (2.3 µs per RHS stage), apparently without contention. Large tables add
  cache misses: the same alpha workload costs 2.3× more per step with a 170 MB table than with a 5 MB one.
- **About a third of the GPU's slots do no useful work.** Of the lane-steps in SIMD-groups that are still
  stepping, 27–39% belong to particles that have already finished. A further 21–27% of attempted steps are
  rejected by the step controller, 40% for SAW. Only 37–56% of slot-steps advance a particle.
- **Compensated state summation fixes most of the float32 conservation floor, at no cost.** On
  conservation-qh at tol 1e-10, the median p_eta drift falls from 5.0e-6 to 3.5e-7 at 64³, against the
  CPU's 1.7e-7. Tight-tolerance cells also take 25–28% less time.
- **The Cartesian-trajectories 0.8× is a bug.** `CatapultCartesianField` hands the GPU a table that is
  not page-aligned, so each of the 100 launches per trace copies 48 MB. Aligning it, with no code change in
  the A/B, gives bitwise-identical results in half the time, about 1.7× faster than the CPU (estimate).
- **About 40–50% of the CPU baseline's time is avoidable.** It goes to numpy-array allocation inside the
  C++ RHS (upstream firm3d's field design); SAW pays more of it. The SAW and vacuum speedups would read
  about 18–25× and 14–16× against a lean CPU path (estimate).
- **The table builds are not where earlier notes put them.** The conservation-qh 64³ build takes 22 s,
  not 55 s; 97% of it is `ndsplines` evaluation and its blocks are independent. The 35 s Cartesian build
  is almost all simsopt building its own `InterpolatedField` lazily.

## 2. How the measurements were taken

- **Machine discipline.** Every run went through the shared `heavy.sh` lock, so no two heavy jobs
  overlapped. A/B pairs ran back to back. The GPU sat in the Maximum performance state during the
  recorded trace (xctrace, below).
- **Uninstrumented numbers** come from master's build (the main venv).
- **Counters** come from the branch `profiling/instrumented` (e8846d17), built into a separate venv:
  - The trace kernel keeps per-slot attempted steps, accepted steps and stage-0 evaluations, plus
    per-block loop iterations and active particle-iterations, in one extra buffer.
  - The wrapper logs each dispatch's steps, active particles, active blocks and GPU-busy time, and
    writes both after every trace when `FIRM3D_METAL_COUNTERS=<prefix>` is set.
  - Its final states were bitwise identical to master's in all five workloads below. Its wall-time
    overhead was 0.1–1.5%.
- **Experiments** run on `profiling/state-sum-experiment`, which branches from the instrumented one:
  - 22351561: increment-first and compensated (Kahan) state sums (`FIRM3D_METAL_STATE_SUM=1|2`).
  - 8bd0c275: padding the threadgroup memory (`FIRM3D_METAL_TG_PAD`).
  - 7c3835d8: batching the gathers (`FIRM3D_METAL_BATCH_LOADS`).
  - Unset, it is master's arithmetic: mode 0 reproduced the filed conservation-qh drifts digit for
    digit.
- **Scratch.** Driver, analysis scripts and raw outputs are in the session scratchpad: `profiling/`
  (GPU) and `profiling-cpu/` (CPU and table builds). None of them is in the repo.

Derived quantities:

- An *RHS evaluation* is one particle's field interpolation plus RHS at one DP5 stage: 6 per attempted
  step, 7 for collisional steps, which redo stage 0 after every kick.
- *Bytes per RHS evaluation* follow from the table layout. Each surface interpolant is 64 floats per
  cell, so 256 B. A flux function is read as 4 floats, because the kernel interpolates it in s alone:
  - Vacuum Boozer: 4 surface + 2 flux columns, 1056 B.
  - Cartesian: 7 surface columns, 1792 B.
  - SAW: 4 surface + 6 flux columns, 1120 B, plus 80 B of harmonics.
  - These are *requested* bytes: what the loads ask for, not DRAM traffic.
- *Lane (slot) utilisation* is attempted particle-steps / (8 × SIMD-group loop iterations): how many of
  a stepping group's 8 particle slots are working. Each slot is 4 of the group's 32 lanes, so this is
  also the lane fraction.
- *ns per block-step* is GPU time / Σ(dispatch steps × active blocks), taken over dispatches with at
  least 90% of blocks active, when the GPU is full.

## 3. Roofline position (step 1)

Ensembles as in the benchmarks' validation legs, all tmax 10 ms and tol 1e-6. Rates use the instrumented
run's GPU-busy time.

| Workload | Ensemble | Table | GPU busy | Accepted steps | Rejected | RHS evals | Accepted steps/s | RHS evals/s | Requested table GB/s | ns per block-step, GPU full | Lane use |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alpha-loss-wistell-a (48³) | 5000 | 170 MB, 6 col | 11.5 s | 1.86e8 | 26.3% | 1.51e9 | 1.6e7 | 1.3e8 | 139 | 243 | 0.69 |
| upstream-boozer-vacuum (15³) | 10000 | 5.2 MB, 6 col | 7.4 s | 3.09e8 | 22.7% | 2.40e9 | 4.2e7 | 3.2e8 | 341 | 99 | 0.69 |
| upstream-boozer-collisional (15³) | 10000 | 5.2 MB, 6 col | 8.8 s | 2.31e8 | 27.4% | 2.23e9 | 2.6e7 | 2.5e8 | 268 | 153 | 0.73 |
| upstream-cartesian (16) | 5000 | about 7 MB, 7 col | 7.6 s | 2.36e8 | 21.4% | 1.80e9 | 3.1e7 | 2.4e8 | 423 | 142 | 0.71 |
| upstream-saw (15³) | 5000 | 8.6 MB, 10 col | 11.6 s | 2.28e8 | 40.1% | 2.29e9 | 2.0e7 | 2.0e8 | 222 + waves | 142 | 0.61 |

Bandwidth figure used: 120 GB/s, Apple's figure for the base M4's 128-bit LPDDR5X-7500.

### What bounds the kernel

1. **DRAM bandwidth does not bound it.** The cache-sized tables are requested at 1.9–3.5× the DRAM
   bandwidth, so most loads hit on-chip caches.
2. **A lone SIMD-group takes 14 µs per DP5 step**, about 2.3 µs per RHS stage. Measured on the last
   dispatches of a trace, which have 1–4 active blocks:
   - The vacuum (5 MB) and alpha (170 MB) tables give the same lone latency.
   - So a lone group's step is not dominated by DRAM misses: its few cells stay cached.
3. **Time per block-step is flat** from 100% down to about 25% of blocks active (vacuum 99 → 104 ns;
   collisional 153 → 154 ns), and rises only once fewer than about 300 blocks remain.
   - The GPU is therefore full above about 300 SIMD-groups.
   - Lone latency / full-load cost = 14 µs / 99–110 ns ≈ 130 groups in flight, about 13 per core.
4. **Threadgroup memory does not limit residency yet.** The padding experiment, vacuum 5000 × 10 ms,
   with the trace kernel's static 1488 B threadgroup memory plus dynamic padding:

   | Padding | 128 B | 1.5 KB | 3 KB | 6 KB | 14 KB |
   | --- | --- | --- | --- | --- | --- |
   | ns per block-step | 110 | 107 | 127 | 201 | 361 |

   - The cost is flat up to about 3 KB per group, then grows roughly in proportion to the memory.
   - So padding does not start to limit residency until about 2.5× today's footprint.
   - Extrapolating the proportional regime puts the crossover at about 4.3 KB per group. That
     corresponds to the ~13 groups per core above if the per-core pool is about 64 KB. Apple does not
     publish the pool size, so this is an inference.
   - Whatever caps residency at about 13 groups per core is something else, most likely registers (the
     xctrace recording showed no register-spill events for our process).
5. **Large tables add cache misses.** The alpha workload, 5000 × 10 ms, at three table resolutions, with
   the same step counts within 2%:

   | Resolution | 15³ | 24³ | 48³ |
   | --- | --- | --- | --- |
   | Table | 5.2 MB | 21 MB | 170 MB |
   | GPU time | 6.35 s | 8.04 s | 12.03 s |
   | ns per block-step | 109 | 153 | 255 |

   - An 8× smaller table (48³ → 24³) gains 33%, consistent with October's "8× smaller only −25%".
   - The large gain comes only once the table fits on chip.

**Headroom.**

- Not from bandwidth.
- From lower per-stage latency: 2.3 µs is about 3000 GPU cycles for a gather, a few barriers and the RHS.
  Section 9 tests one suspected cause; that attempt failed.
- From higher residency: fewer registers.
- From less wasted work: the idle and rejected slots of section 5.
- For large tables, from a smaller footprint.

## 4. GPU counters and Metal System Trace (step 2)

- **Tools.** Xcode is installed, and `xcrun xctrace` (27.2) provides the Metal System Trace template and
  the Metal GPU Counters instrument.
- **Recording.** I recorded one uninstrumented trace: upstream-boozer-vacuum, 10000 × 3 ms, a 45 MB
  `.trace`. What it gave:
  - The GPU was in the Maximum performance state for 2.21 of the 2.24 s; the 20 ms at Minimum came at
    launch.
  - No register-spill events for the python process (the only spills recorded were loginwindow's and the
    Dock's).
  - Command-buffer intervals, consistent with `FIRM3D_METAL_PROFILE` (GPU busy 99.2% of the loop, 0.36 ms
    host gap per dispatch).
- **The limiter counters could not be read from the CLI.**
  - The counter instrument records its default counter set, which on the M4 is only "RT Unit Active".
  - The limiter, occupancy and last-level-cache counter sets are chosen in the Instruments UI, and
    `xctrace record --show-recording-options` exposes no setting for them.
  - `MTLCounterSampleBuffer` exposes only timestamps on Apple GPUs, so the instrumented build cannot get
    them either.
- **What Neil can do in Xcode.** Two artefacts are in the session scratchpad: `profiling/out/vacuum.trace`
  (System Trace) and `profiling/out/vacuum_dispatch2.gputrace`, a 7.5 MB GPU capture of the second
  dispatch made with `FIRM3D_METAL_CAPTURE`.
  - Opening the capture in Xcode's Metal debugger and profiling it gives the limiter, occupancy and cache
    counters. That would confirm or refute the register-residency and latency reading of section 3.
  - Or record again in Instruments with the "Performance Limiters" counter set selected.
  - Those counters are what item H in section 9 needs.
  - The scratchpad can be cleared at reboot; rerun the last two commands under Reproducing if it is.

## 5. Lane utilisation (step 3)

From the counters. *Idle* means a slot whose particle has finished (lost or at tmax) while others in its
group still step. Attempted steps here include the rejected ones.

| Workload | Lane use | Useful (accepted / slot-steps) | Steps per particle: mean, max | std / mean | Compaction gain (model) |
| --- | --- | --- | --- | --- | --- |
| upstream-boozer-vacuum (losses) | 0.692 | 0.535 | 4.0e4, 8.2e4 | 0.39 | 1.40× |
| alpha-loss-wistell-a (losses) | 0.690 | 0.508 | 5.0e4, 1.9e5 | 0.33 | 1.28× |
| upstream-boozer-collisional | 0.729 | 0.529 | 3.2e4, 7.5e4 | 0.28 | 1.31× |
| upstream-cartesian (no losses) | 0.708 | 0.556 | 6.0e4, 9.4e4 | 0.31 | 1.38× (1) |
| upstream-saw (losses) | 0.612 | 0.367 | 7.6e4, 1.6e5 | 0.46 | 1.54× (1) |

(1) With an assumed lone-step latency of 15 µs: these traces end with no lone dispatch to measure it from.

Notes:

- Every block runs exactly as many loop iterations as its longest particle needs within each dispatch
  ("sum over blocks of max-particle steps" equals the iteration count).
- Idle slots come from particles that finish early: lost ones, and survivors that need fewer steps and
  reach tmax sooner.
- **The compaction model.**
  - Each dispatch costs `steps × max(active blocks × c_full, L1)`, with c_full and L1 measured from the
    same trace.
  - It reproduces the measured GPU time to within 0–5%.
  - It then repacks the active particles into full blocks at every dispatch boundary, about every 50 ms,
    150–240 times per trace.
  - Repacking only at boundaries leaves the idle time of particles that finish mid-dispatch; the model
    includes that.
- **The tail.** Repacking cannot help once fewer groups remain than the GPU holds. A trace then runs at
  one group's latency, 14 µs per step:
  - alpha-loss-wistell-a spends 1.6 s of its 11.5 s (14%) in dispatches with under 10% of blocks active,
    finishing a few particles that need 4× the mean step count.
  - The same latency explains small ensembles: 100 vacuum alphas take 1.1 s, which is their longest
    particle's 82k steps × 14 µs.
  - A CPU core takes an estimated 3–4 µs per vacuum step (section 6), so the CPU beats a lone GPU
    SIMD-group about 4× per particle.
- **Rejected steps** cost the same as accepted ones.
  - The controller is the CUDA kernel's, which ports boost's: grow at err < 0.5, hold for 0.5 ≤ err ≤ 1,
    shrink on err > 1. It rejects 21–27% of steps.
  - It rejects 40% on SAW, whose wave profiles Phihat(s) are piecewise linear, on the CPU too: every knot
    crossing is a slope discontinuity.
  - The CPU uses the same controller. I could not count its steps (section 6), so whether it rejects as
    often is not measured.

## 6. CPU-side profile (step 4)

Method:

- One rank, `OMP_NUM_THREADS=1`, the leg's own field build, tmax 10 ms, master's build.
- Python level: cProfile. Native level: `sample` attached mid-trace. The firm3dpp binary is stripped, so
  its own frames show only as a module total.

| Run | Wall | Per particle | CPU ms per µs traced |
| --- | --- | --- | --- |
| upstream-boozer-vacuum (ARIES-CS), 100 particles | 14.2 s | 142 ms | 0.0145 |
| upstream-saw (ATEN + 5 harmonics), 40 particles | 27.5 s | 687 ms | 0.0763 |
| Same 40 ATEN particles without waves | 6.8 s | 171 ms | 0.0175 |

**Where the time goes**, as main-thread self time:

| Self time in | Vacuum | SAW |
| --- | --- | --- |
| firm3dpp's own code | 40% | 33% |
| numpy plus the CPython C-API | 42% | 51% |
| libsystem string and memory functions (strcmp, memmove) | 5% | 7% |
| libm | 4% | 4% |
| malloc | 3% | 1% |

- The numpy and CPython frames are numpy-array creation, taking the GIL, inside the C++ RHS:
  `PyArray_NewFromDescr`, `PyGILState_Ensure`, `PyCapsule_GetPointer`.
- Python itself costs nothing: 136 Python calls in a whole trace, all of the time inside
  `particle_guiding_center_boozer_perturbed_tracing`.

**Why.** The fields hold `xt::pytensor` (numpy-backed) arrays, and the RHS path allocates them on every
call:

- In `boozermagneticfield_interpolated.h`, each flux-function `_X_impl` copies the points into new arrays.
- In `tracing.cpp`, `modB_derivs_ref()` is copied rather than bound by reference.
- The SAW path adds more per call:
  - `ShearAlfvenWave::set_points` makes a new numpy view array.
  - The RHS then calls seven or more wave getters, each resizing and copy-assigning a pytensor, with
    `field_type == "vac"` string comparisons on the way (the strcmp time).

**Size of the effect.**

- Batched over 200k points, so that the overhead is amortised, the native cost per point is:
  - 178 ns for the vacuum quantities;
  - 253 ns for the SAW `set_points`, which includes all 5 harmonics.
- So the waves' arithmetic is about 1.4× an equilibrium evaluation, at most 2.4× per RHS, yet the
  observed SAW/no-wave cost ratio is 4.4×.
- The difference is per-call allocation, and possibly more steps.

**Per-step cost.**

- I could not count CPU steps: the binary is stripped and has no step counter, and a debugger breakpoint
  counter hung.
- If the CPU takes the GPU's step counts (same DP5, same controller, same tol; an estimate), it costs:
  - about 3.5 µs per vacuum step, 0.6 µs per RHS evaluation;
  - about 9 µs per SAW step, 1.5 µs per RHS evaluation.
- That makes the CPU SAW step about 2.6× a vacuum step, while the Metal SAW step costs 1.43× a vacuum one:
  142 against 99 ns per block-step at full load.

**Conclusion.**

- The CPU baseline does avoidable work: about 40–50% of its time is numpy allocation, and SAW pays more of
  it.
- This is upstream firm3d's field design, not something the benchmark adds, so the comparison is fair to
  firm3d as shipped.
- But it inflates the headline speedups against what a lean C++ tracer would achieve. Estimate: the CPU
  would be 1.7–2× faster on vacuum and 2–2.5× on SAW, so SAW 44× would read about 18–25× and vacuum 27×
  about 14–16×.

## 7. Table builds (step 5)

**conservation-qh `boozer_interpolant`** (BoozerSplineField, no-K):

| Resolution | Grid points | Blocks | Build | Table | Peak RSS |
| --- | --- | --- | --- | --- | --- |
| 48³ | 3.05 M | 24 | 9.3 s | 340 MB | 1.5 GB |
| 64³ | 7.19 M | 55 | 22.1 s | 805 MB | 3.0 GB |

- **The 55 s did not reproduce.** The 64³ build took 22.1 s serialised, the same as the filed
  2026-12-05 run's 22.0 s. The 44–92 s quoted earlier was taken under contention or on older code.
- Building the spline field itself (`compute_full_grid_IFT`, which already accepts a communicator) takes
  another 8.2 s.
- **cProfile at 48³:** 97% of the time is in `ndsplines.NDSpline.__call__`, 96 calls (24 blocks × |B| and
  its 3 derivatives):
  - `c_einsum` 30%;
  - `compute_basis_coefficient_selector` 27%;
  - array work inside the call 40%.
- The flux functions take 0.04 s. The column gather and reorder take about 0.05 s.
- There is no Fourier summation at this stage; it happens in the spline-field build.
- The native `sample` of the 64³ build hung, but cProfile is conclusive.

**Estimated gains** (estimates):

- Evaluating |B| and its derivatives in one `ndsplines` pass, so the basis selector runs once instead of
  4 times: −20 to −30%.
- Evaluating the blocks in parallel, since they are independent: about 5–6× on the M4's 10 cores, to
  roughly 4–5 s at 64³. Watch memory: about 1.5 GB per worker at 48³.
- Evaluating the B-spline on the GPU: under 1 s, but a new kernel.

**Parallel blocks, implemented (2026-12-06).**

- `boozer_interpolant` and `boozer_saw_interpolant` (now blocked too) evaluate the same 2^17-point blocks
  in up to 8 threads. Each thread evaluates on its own copy of the field (`_evaluation_copy`), which shares
  the field's splines but not its points, caches or `ndsplines` workspaces.
- Threaded: `BoozerSplineField` and `BoozerRadialInterpolant` without a communicator. Every other field,
  and every machine with one CPU, keeps the serial loop.
- Every suite benchmark's table, built with `bc.build_field(cfg)` as the legs build it, is byte-identical
  to master's (SHA-256 of the float64 table, and maxJ). That covers conservation-qh at all four
  resolutions and both SAW tables.

| Field | Resolution | Serial (master) | Threaded | Speedup |
| --- | --- | --- | --- | --- |
| conservation-qh, `BoozerSplineField` | 48³ | 9.35 s | 2.13 s | 4.4× |
| conservation-qh, `BoozerSplineField` | 64³ | 22.06 s | 4.83 s | 4.6× |
| upstream-boozer-vacuum, `BoozerRadialInterpolant` | 48³ | 0.84 s | 0.28 s | 3.0× |
| upstream-boozer-vacuum, `BoozerRadialInterpolant` | 64³ | 1.97 s | 0.65 s | 3.0× |

How the timings were taken:

- Means of two runs each, alternated, in one process under the machine lock, from `boozer_interpolant` in
  float64.
- Peak RSS of a fresh process building the 64³ float64 table: 4.35 GB serial, 5.71 GB threaded. That is
  about 0.2 GB per extra thread, for its copy's `ndsplines` workspace.

**Why threads.** The evaluation is numpy and `ndsplines` work, which releases the GIL:

- 8 blocks at 48³ took 3.21 s on 1 thread, 1.64 s on 2, 0.88 s on 4 and 0.66 s on 8.
- Processes were the alternative. The Metal backend runs in the same process, which macOS cannot safely
  fork once Metal is initialised. The fields do not pickle, so spawned workers would each rebuild the field
  (8.2 s for the conservation spline field) and hold a copy of it.
- `InterpolatedBoozerField` evaluates in C++ under the GIL (no binding releases it), so it stays serial. Its
  48³ table takes 0.6 s.

**The Cartesian table, re-measured (2026-12-06):** nothing to parallelise on our side.

- simsopt's lazy `InterpolatedField` build takes 7.6 s in `B_cyl` and 26.9 s in `GradAbsB_cyl`.
- It holds the GIL throughout: a ticker thread ran 148 times in those 34 s.
- simsopt 1.11.1's macOS wheel links no OpenMP, so the build is single-threaded whatever `OMP_NUM_THREADS`
  says.
- Making it parallel means changing simsopt.

**The Cartesian table** (upstream-cartesian-trajectories, resolution 30, 35 s filed), from a replica of
`cartesian_interpolant` checked bitwise against the real table:

- 34 s is simsopt's `InterpolatedField` building its own interpolants lazily on first evaluation:
  - `set_points_cyl` + `B_cyl` 7.6 s;
  - `GradAbsB_cyl` 26.7 s.
- The pure-Python loops take 0.8 s.
- Vectorising our loops would save under 1 s. The build is a simsopt matter; it ran single-threaded under
  `OMP_NUM_THREADS=1`.

**The Cartesian trajectories 0.8×.**

- `CatapultCartesianField` never got the page-aligned table of eb957f71. With `FIRM3D_METAL_PROFILE=1`
  each of the 100 launches per trace prints "field table: 48384000 bytes, copied".
- A/B in one process, re-wrapping the same table with `_page_aligned_table` and no code change:

  | Ensemble | Copied (now) | Page-aligned |
  | --- | --- | --- |
  | 100 particles | 0.49 s | 0.21 s |
  | 1000 particles | 0.55–0.82 s | 0.27–0.54 s |

- Final states are bitwise identical.
- Expected validation result: Metal 0.27 s against the CPU's 0.45 s, about 1.7× instead of 0.8×
  (estimate). The CPU still wins at 100 particles.
- After the fix, about 2.1 ms per launch remains:
  - 3 dispatches per launch, ramping 8 → 16 → 32 steps;
  - the GPU busy 59–80% of the loop;
  - 14% Python bookkeeping in `_save_trajectories`.

## 8. The float32 conservation floor: compensated state summation

- **Clock and state.** Master already keeps the clock as a Kahan sum (`t_lo`). The state is not
  compensated: the kernel adds each stage's increments onto the float32 state one term at a time, as CUDA
  does, so every stage rounds up to 6 times against the state's magnitude.
- **The hypothesis.** The floor is state rounding. Evidence: on master, tightening the tolerance from
  1e-8 to 1e-10 raises the drift from 1.9e-6 to 5.2e-6 at 32³. Rounding that accumulates per step grows
  like √(steps), here about 8× more steps (√8 ≈ 2.8, observed 2.7×). RHS noise would shrink with smaller
  steps instead.
- **The deciding experiment.** Run the conservation-qh Metal leg (5000 markers, 100 µs, dt_save 10 µs)
  at 32³ and 64³, tol 1e-8 and 1e-10, under three state sums: master's; increment-first (sum a stage's
  increments, then add them to the state once); and increment-first plus a compensated (Kahan) accepted
  state, which keeps a float32 compensation term per component across dispatches.
  - The floor is state rounding if the compensated drift falls towards the CPU's.
  - It is the float32 table or RHS if the drift does not move.

| Cell | Master | Increment-first | + Kahan state | CPU (filed) | Master wall | Kahan wall |
| --- | --- | --- | --- | --- | --- | --- |
| 32³, tol 1e-8 | 1.88e-6 | 1.15e-6 | 8.4e-7 | 6.9e-7 | 0.35 s | 0.35 s |
| 32³, tol 1e-10 | 5.16e-6 | 2.09e-6 | 3.9e-7 | 2.7e-7 | 2.88 s | 2.09 s |
| 64³, tol 1e-8 | 2.89e-6 | 2.30e-6 | 2.0e-6 | 1.9e-6 | 0.52 s | 0.50 s |
| 64³, tol 1e-10 | 4.96e-6 | 2.22e-6 | 3.5e-7 | 1.7e-7 | 3.39 s | 2.55 s |

The figures are median per-marker drifts, max_t |Δp_eta| / (q |ψ_edge|). Master's column reproduces the filed
2026-12-05 run exactly.

Findings:

- **State rounding sets the floor.** With a compensated state, the GPU's best drift is 3.5e-7, within
  about 2× of the CPU's 1.7e-7 (was 29×). Tightening the tolerance now helps, as it does on the CPU.
- **Tight tolerances get faster.** At tol 1e-10 both new sums take 25–28% less time than master,
  presumably because rounding noise no longer makes the step controller reject steps (step counts were
  not recorded in this run). At tol 1e-8 the wall is unchanged.
- **The loss workloads move only within noise.** At tol 1e-6 (vacuum and SAW, 5000 × 10 ms) the Kahan
  state is 1% slower and attempted steps change by under 0.1%. Loss counts change within Poisson noise
  (514 → 497 and 624 → 611 of 5000), because the trajectories are chaotic: no longer bitwise equal to
  master's.
- **The cost.** 16 B more device memory per particle, and 128 B more threadgroup memory per group, well
  inside the residency headroom of section 3.
- **The same pattern is in CUDA.** `build_state` in `cuda_kernel.cu` sums increments onto the state term
  by term, so upstream's single precision has the same floor. It is worth telling upstream.

## 9. Ranked candidate changes

Ranked by measured or bounded gain per unit of cost and risk.

- *Speed* changes keep results bitwise identical.
- *Numerical* changes alter trajectories and need Neil's choice plus revalidation (benchmark sanity
  checks, CPU-vs-GPU loss and moment comparisons, the conservation floor).

| # | Change | Kind | Gain | Cost | Risk |
| --- | --- | --- | --- | --- | --- |
| A | Page-aligned Cartesian table (`_page_aligned_table` in `CatapultCartesianField`) | speed | Measured: Cartesian trajectories 0.49 → 0.21 s at 100 particles; validation about 0.8× → 1.7× vs CPU (estimate) | A few lines | Very low; bitwise identical (checked) |
| B | Compensated (Kahan) state with increment-first stage sums | numerical | Measured: conservation floor 5.0e-6 → 3.5e-7 at tol 1e-10 (CPU 1.7e-7); tol-1e-10 cells take 25–28% less time; loss workloads ±1% time | About 40 lines plus a buffer | Low; trajectories change, loss counts within noise |
| C | Compact active particles between dispatches | speed | Model: 1.28–1.54× on full-GPU traces (vacuum 1.40×, alpha 1.28×, SAW 1.54×) | Medium: permute per-particle buffers and the FSAL slot, keep Philox keyed by original index | Medium; must stay bitwise identical, testable |
| D | Carry the dispatch size across launches | speed | Bounded: the first 3 dispatches of each launch cost about 11 ms extra for 10000 vacuum particles (in part GPU clock ramp-up, which carrying cannot fix); 10–25% on multi-launch traces (conservation cells, trajectories), under 1% on single-launch 10 ms traces | Small (a static in the wrapper) | Low; bitwise identical |
| E | Parallel table build (blocks over processes or threads; one `ndsplines` pass for \|B\| and derivatives) | speed (setup) | Estimate: 64³ build 22 s → 4–5 s; −20–30% from the single pass alone | Small to medium | Low; the table is bitwise identical if evaluated per block as now |
| F | In-kernel trajectory saving | speed | Bounded by the per-launch overhead: about 2.1 ms × 100 launches = 0.2 s of the 0.27 s Cartesian-trajectories trace after A (estimate) | Large: device output buffer, row counts, the step-boundary rule | Medium |
| G | Overlap command buffers (double buffering) | speed | Measured bound: host gaps are 0.7–1.9% of the loop on 10 ms traces; up to 20–40% inside short launches (GPU busy 59–80%) | Medium: needs a second state set or split blocks | Medium (results stay identical if the blocks are split) |
| H | Lower per-stage latency or register use (higher residency) | speed | Unknown until the Xcode counters name the limiter; the one cheap attempt failed (note below) | Medium to large | Medium |
| I | A PI step controller, or C¹ SAW profiles | numerical | Bounded: rejections are 21–27% (SAW 40%) of attempted steps; a PI controller typically rejects well under that, so about 10–20% fewer steps (estimate) | Small in the kernel; must change the CPU too for comparable benchmarks | Medium; changes trajectories on both backends and departs from upstream |
| J | Deduplicate the table (store each grid point once, 2.3× smaller at 64³) | speed and memory | Bound from the resolution sweep: at most about 15% for 170 MB tables, none for cache-sized tables, possibly negative (16 short segments per interpolant instead of 2 full lines); memory 2.3× smaller | Medium: new layout, new gather | Medium |
| K | Hand the last few particles to the CPU | speed | Bounded by the tail: 14% of alpha-loss GPU time, about 0 on traces without stragglers | Large (a hybrid scheduler) | Medium |
| L | GPU symplectic integration | numerical | Long-time conservation, not speed; B already brings the float32 floor within 2× of the CPU | Large: implicit steps, per-particle iteration counts diverge in a SIMD-group, needs second derivatives in the table | High |

Not GPU changes, but bearing on the headline numbers:

- **A lean C++ RHS path upstream.** No pytensor allocations in the RHS; references instead of copies.
  - Gain: the CPU 1.7–2.5× faster (estimate), shrinking every Boozer speedup accordingly.
  - Cost: in upstream code, the PR route.
- **Report the CPU baseline's overhead next to the SAW speedup**, so readers do not read 44× as a
  hardware ratio.

**Tested and rejected: batching the gathers** (7c3835d8, `FIRM3D_METAL_BATCH_LOADS=1`).

- The idea: if each interpolant's loads wait for the previous interpolant's SIMD-shuffle reduction, the
  memory latencies serialise, which could explain the 2.3 µs stage. So the change loads every interpolant
  into a local array first, then reduces.
- Results were bitwise identical, but the change was slower in all four A/B pairs, alternated:
  - vacuum 100 particles: +17%;
  - vacuum 5000: +24%;
  - alpha 5000: +8%;
  - SAW 5000: +21%.
- The lone-group latency rose too, so the cost is not only lost residency. The local array is indexed with
  a runtime trip count, which likely puts it in stack memory.
- This rules out that form, not the hypothesis. A version unrolled over compile-time column counts (a
  function constant per RHS) would test it cleanly.

## 10. Decisions for Neil

1. Fix A, the Cartesian table copy? It is a missed piece of eb957f71 rather than a new idea, with bitwise
   identical results.
2. Adopt B (increment-first plus Kahan state)? It changes trajectories, so the suite's Metal results would
   need a rerun. It removes most of the float32 conservation gap. Tell upstream about the CUDA
   equivalent?
3. Which speed items to prototype: C (compaction) and D (dispatch size) for the GPU, E (parallel table
   build) for setup.
4. Open the GPU capture in Xcode (section 4) to read the limiter and occupancy counters, which the CLI
   could not.
5. Whether the README should qualify the SAW and vacuum speedups with the CPU baseline's allocation
   overhead (section 6).

## Reproducing

All commands go through `heavy.sh`, run from `benchmarks/` with `PYTHONPATH=.`.

- **Counters.** Build `profiling/instrumented` into a worktree venv, then trace with
  `FIRM3D_METAL_COUNTERS=<prefix>`. The kernel's counters and the dispatch log land at
  `<prefix>.<n>.blocks` and `<prefix>.<n>.dispatch.csv`.
- **State-sum experiment.** On `profiling/state-sum-experiment`, run `FIRM3D_METAL_STATE_SUM=<0|1|2>`
  with `python -m tooling.legs.metal_conservation <config> out.json`, using a copy of the conservation-qh
  config with resolutions [32, 64] and tolerances [1e-8, 1e-10].
- **Metal System Trace.**
  `xcrun xctrace record --template 'Metal System Trace' --instrument 'Metal GPU Counters' --launch -- <python> <driver>`.
- **GPU capture.** `MTL_CAPTURE_ENABLED=1 FIRM3D_METAL_CAPTURE=<path>.gputrace` on any Metal trace.
