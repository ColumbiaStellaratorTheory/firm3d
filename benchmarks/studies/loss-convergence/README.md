# Study: which error source sets the CPU-vs-GPU loss difference?

[← All benchmarks](../../README.md)

**Question.** The loss benchmarks compare the MPI CPU tracer with the
Metal GPU and see one difference in the markers lost, the sum of four
error sources:

- **(a)** the CPU's field interpolant, against the exact field;
- **(b)** the GPU's tricubic table, against the exact field;
- **(c)** float32 against float64 (and the two integrators' own
  implementations of Dormand–Prince 5(4));
- **(d)** the ODE tolerance.

Which of them dominates, and is the suite's 48³ field converged? The
[conservation benchmark](../../suite/conservation-qh/README.md) scans
resolution and tolerance against a conserved quantity; this study does
the same for the loss benchmarks, on their own markers and their own
loss statistics. A check against a code other than FIRM3D is planned in
[docs/metal/outside-code-check.md](../../../docs/metal/outside-code-check.md).

## Answer (M4 MacBook Pro, 2026-12-05)

**No single source dominates: every CPU-vs-GPU difference measured is
the size of the chaotic floor, and 48³ is converged** for the loss
statistics, for both backends. In detail:

- **The floor is what a float32 roundoff does.** Raising every
  marker's starting s by two float32 ulps changes the fate of 3
  of ~45 lost Wistell-A markers (5,000 traced), of 75–89 of ~630
  (50,000 traced), and of 715 of ~1,030 in upstream-boozer-vacuum,
  whose losses are mostly chaotic. Any change to the numerics
  (resolution, tolerance, precision) perturbs the orbits by at
  least that much, so a comparison means something only beyond
  the floor's spread.
- **Field resolution, (a) and (b): converged at 24³ already** for
  loss statistics. On 50,000 Wistell-A markers the GPU loses 634,
  631 and 623 at 24³, 48³ and 80³ (24 vs 80: +1.8%, 95% CI −1.3% to
  +5.0%; 48 vs 80: +1.3%, −1.8% to +4.4%), within the floor
  (+1.7% and +0.5% for the two nudges). The CPU loses 43 at 48³ and
  at 64³. In upstream-boozer-vacuum every table from 15³ to 64³ is
  within ±2.5% of 64³, against a floor of −3%.
- **The CPU's interpolant and the GPU's table are one function**, as
  the design below argues: at 48³ they differ by 5e-7 of |B| (float32
  rounding of the table), a table sampled from the CPU interpolant
  gives the same fates and loss times as one sampled from the exact
  field, and the study's runs of the suite's settings reproduce the
  filed suite runs bit for bit (both legs of alpha-loss-wistell-a and
  of upstream-boozer-vacuum).
- **Tolerance, (d): no effect at the resolution of 50,000 markers.**
  The GPU at 1e-7 against 1e-6 loses −0.8% (−4.0% to +2.5%) of
  ~630; the CPU at 1e-8 against 1e-6 loses 42 against 43. On the
  first 5,000 markers alone the GPU's 1e-7 run lost 39 against 48
  (10 / 1 discordant, p 0.012), but the 50,000-marker run, which
  contains those 5,000, shows no shift: with 16 comparisons on the
  5,000-marker case one p below 0.05 is expected by chance.
- **Precision, (c): within the floor.** At the same field and
  tolerance, the GPU against the CPU: +12% (+0% to +27%) of ~45 at
  48³ (the suite's 48 vs 43), +2% (−11% to +18%) at 64³, and −0.3%
  (−5.2% to +4.9%) of ~1,050 in upstream-boozer-vacuum. The suite's
  48-vs-43 Wistell-A difference is a fluctuation of the same size as
  the GPU's own 48³-vs-80³ one on the same markers (48 vs 43, 2 / 7
  discordant).
- **The field error is small and falls as expected:** the largest
  |B| error of the 48³ table is 2e-5 of |B| (rms 1.2e-6), of ∇|B|
  1.5e-4; at 64³ and above |B| reaches float32 rounding (rms 1.5e-7
  to 2e-7).

What the study cannot exclude: a common error of every FIRM3D trace
(booz_xform's truncation, the radial splines, the guiding-centre
equations), which needs an outside code; and differences below about
3% in loss fraction, which need more than 50,000 markers or a CPU
run of that size (about 25 minutes on 10 ranks).

![Change in markers lost per comparison](results/2026-12-05_Mac16-1_M4-10gpu/plots/comparisons.png)

*Each comparison's change in markers lost (b against a) with its 95%
interval, a paired bootstrap over markers (as on the benchmark pages);
the label gives how many markers' fates differ. The shaded band is the floor comparison's interval.
Orange: a Metal run is compared; blue: two CPU runs.*

![Loss fraction against field resolution](results/2026-12-05_Mac16-1_M4-10gpu/plots/loss_vs_resolution.png)

*Loss fraction against field resolution, with each run's own exact
(Clopper–Pearson) 95% interval. The runs follow the same markers, so
their differences are far smaller than these intervals suggest; the
comparisons above measure them. Open markers: a tighter tolerance (GPU
1e-7, CPU 1e-8), the suite's table of the CPU interpolant, and the
nudged starts.*

![Field error of the GPU table](results/2026-12-05_Mac16-1_M4-10gpu/plots/field_error.png)

*Largest error of each Metal table against the exact field at 20,000
random points, as the kernel interpolates it in float32, scaled by the
largest value: |B| and the worst component of ∇|B|.*

### Numbers

| Case | Run | Lost | Note |
| --- | --- | --- | --- |
| Wistell-A, 5,000 | CPU 48³, tol 1e-6 (suite) | 43 | 152 s on 10 ranks |
| | CPU 64³, tol 1e-6 | 43 | 232 s on 5 ranks |
| | CPU 48³, tol 1e-8 | 42 | 332 s on 10 ranks |
| | GPU 24³ / 32³ / 48³ / 64³ / 80³, tol 1e-6 | 43 / 44 / 48 / 44 / 43 | 8–14 s |
| | GPU 48³, table of CPU interpolant (suite) | 48 | same fates as 48³ |
| | GPU 48³, tol 1e-7 | 39 | 17 s |
| | GPU 48³, starts nudged | 45 | 3 fates differ |
| Wistell-A, 50,000 | GPU 24³ / 48³ / 80³, tol 1e-6 | 634 / 631 / 623 | 63–125 s |
| | GPU 48³, tol 1e-7 | 626 | 143 s |
| | GPU 48³, starts nudged up / down | 642 / 634 | 75 / 89 fates differ |
| upstream-boozer-vacuum, 10,000 | CPU 15³ / 48³, tol 1e-6 | 1036 / 1052 | 220 / 236 s on 10 ranks |
| | GPU 15³ / 24³ / 32³ / 48³ / 64³, tol 1e-6 | 1033 / 1020 / 1071 / 1049 / 1045 | 7–18 s |
| | GPU 15³, tol 1e-7 | 1051 | 13 s |
| | GPU 15³, starts nudged | 1002 | 715 fates differ |

Every table, with the intervals, McNemar p-values and field errors, is
in [`summary.md`](results/2026-12-05_Mac16-1_M4-10gpu/summary.md).
The study's runs took about 40 minutes of machine time in all.

Notes on the run:

- **Per-marker files of the 50,000-marker case are not in the
  repository:** each is 0.93 MB, above the repository's 500 KB file
  limit (`check-added-large-files`). Their records (losses, timing,
  field error, provenance) are; `summary.md` and the plots were made
  with them present. Rerunning `report` without them keeps those
  runs' losses and leaves their comparisons out.
- Two runs (`wistell-a/cpu-48`, `wistell-a/gpu-48-nudged`) file
  `dirty: true`: the only uncommitted tracked change then was the
  link to this study in `benchmarks/README.md`, committed during the
  run; no code differed from their commit. All runs traced with the
  same firm3d build (`firm3d_build.sha256` in each record).
- The GPU's trace time grows with the table: 8 s at 24³, 11 s at
  48³, 14 s at 80³ for 5,000 markers, so a finer table than 48³ costs
  speed and buys no loss accuracy.

## Design

Each case traces one suite benchmark's validation markers again (its
equilibrium, particle, seeded sampling and tracing time, read from the
suite config), changing one error source at a time. Every run of a case
samples its markers from the benchmark's own field at the benchmark's
resolution, whatever resolution it then traces, so all runs follow the
same markers (each run files their SHA-256, and the report checks it).
Each pair of runs in `comparisons` differs in one source, and is
compared marker by marker with the suite's physics check
(`tooling/analysis/physics_check.py`): the markers whose fate differs,
McNemar's exact test on how they split, and the change in markers lost
with its exact 95% interval.

- **GPU table scan (b).** Metal tables of the exact field (the
  `BoozerRadialInterpolant`, as upstream's examples tabulate it) at
  24, 32, 48, 64 and 80 cells for Wistell-A, 15 to 64 for
  upstream-boozer-vacuum, tolerance 1e-6, each against the finest.
- **CPU interpolant (a).** The CPU at the suite's resolution and at a
  finer one, tolerance 1e-6.
- **Tolerance (d).** The GPU at 1e-7 against 1e-6, and the CPU at
  1e-8 against 1e-6, at the suite's resolution.
- **Precision (c).** The GPU against the CPU on the same field at the
  same resolution and tolerance.
- **Statistical power.** With about 45 of 5,000 Wistell-A markers
  lost, only changes of 30% or more are detectable, so the GPU (cheap)
  also traces the first 50,000 markers of the same ensemble (about
  630 lost), at 24³, 48³ and 80³ and at tolerance 1e-7.
- **The floor.** The GPU with every marker's starting s raised by
  2.4e-7 (about two float32 ulps). Orbits near the loss boundary are
  chaotic, so any perturbation flips some fates; this run measures how
  many a perturbation the size of float32 roundoff flips, and every
  other comparison is read against it.
- **Field error.** Each GPU run also evaluates its table, with the
  Metal kernel's own interpolation, at 20,000 random points (s in
  [0.01, 1]), against the exact field and, at the suite's resolution,
  against the CPU's interpolant.

The CPU interpolant and the GPU table are the same function at the
same resolution: both are piecewise Lagrange cubics on the same
(3N+1)³ equispaced nodes over the same symmetry-reduced domain
(`InterpolatedBoozerField` with `UniformInterpolationRule(3)`, and
`catapult.utils.boozer_interpolant` read by the kernel's tricubic
interpolation). So (a) and (b) are one discretisation, measured once on
the GPU (cheap) and checked once on the CPU, and a table sampled from
the CPU's interpolant equals one sampled from the exact field up to
float32 rounding of the node values.

## Running it

From `benchmarks/`, each run is one process (a CPU run under `mpiexec`
on its configured ranks), so that each can go through a machine lock
of its own:

```sh
OUT=studies/loss-convergence/results/$(date +%F)_<machine>
../.venv/bin/python -m tooling.convergence.run plan \
    studies/loss-convergence/config.yaml "$OUT"   # one command per run
# run each printed command, one at a time; then
../.venv/bin/python -m tooling.convergence.report \
    studies/loss-convergence/config.yaml "$OUT"
```

`plan` lists only the runs `OUT` does not hold yet, so an interrupted
study resumes where it stopped. Each run writes `CASE/RUN.json` (this
config, the benchmark config it traced, git commit and dirty flag,
machine, timing, losses, field error) and `CASE/RUN_final_states.npz`;
`report` writes `summary.md`, `summary.json` and `plots/`. The study is
not part of `run_benchmark.py --all`, and CI runs only its unit tests
(`tests/benchmarks/test_convergence_study.py`).

Memory, measured with `/usr/bin/time -l` on the M4: a CPU rank peaks at
0.8 GB at 48³ and 1.7 GB at 64³, so the 64³ run uses 5 ranks (the
`ranks` of each CPU run in `config.yaml`); every Metal run peaked at
3.7–3.9 GB, at 5,000 and at 50,000 markers alike.
