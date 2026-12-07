# Benchmark: alpha losses in Wistell-A

[← All benchmarks](../../README.md)

The traced alpha particle is pinned in `config.yaml` rather
than taken from firm3d, whose alpha mass changed on 2026-10-31 (from two
proton plus two neutron masses to the measured alpha mass, 0.76% lighter).
Runs filed before 2026-12-03, under this name and as
`alpha-loss-wistell-a-v2`, are in `results/archive/`; the numbers quoted in
the prose below come from them.

**Question:** how much faster is the Metal GPU than all CPU cores of the
same Mac at production ensemble sizes, and does float32 reproduce the
float64 loss statistics? The original acceptance gate was a ≥3× speedup at
production ensemble sizes on a base M4.

## What is traced, and how

- **Markers:** fusion-birth alpha particles (3.5 MeV). Birth positions are
  sampled from a D–T reactivity profile peaked on axis
  (`n_D = 1 − s⁵`, `T = 11.5 (1 − s)` keV); parallel velocities are sampled
  uniformly in pitch. Sampling is seeded (seed 42), so both tracers
  integrate bit-identical initial conditions.
- **Field:** Wistell-A vacuum equilibrium scaled to ARIES-CS size
  (`examples/inputs/boozmn_aten_rescaled.nc`), tabulated on a 48³ grid with
  degree-3 interpolation, vacuum enforced — the `gc_vac` guiding-centre
  equations in Boozer coordinates, as in `examples/gpu_boozer_tracing`.
- **Integrator:** adaptive Dormand–Prince 5(4) with `abstol = reltol = 1e-6`
  on both backends. CPU: float64, boost odeint, MPI-parallel over
  particles, one rank per physical core. GPU: float32, the CATAPULT port
  to Metal, 8 particles per 32-thread SIMD-group.
- **Loss criterion:** a marker is lost when it crosses the `s = 1` flux
  surface; otherwise it survives to `tmax`. Trajectories are not stored
  (`forget_exact_path=True`), matching production loss-fraction runs.

Two workloads, defined once in `config.yaml`:

1. **Scaling leg** — ensembles of 100 to 10,000 markers traced for 1 ms,
   measuring how wall time grows with ensemble size.
2. **Validation leg** — 5,000 markers traced for 10 ms, comparing the full
   loss-fraction history, not just wall time.

## Results

<!-- make_plots:summary -->
| Machine | Runs | CPU ranks | 10,000 × 1 ms: CPU / GPU | Speedup | 5,000 × 10 ms: CPU / GPU | Speedup | Lost, CPU / GPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 2 | 10 | 31.7 s / 2.5 s | 12.8× | 156.7 s / 13.0 s | 12.0× | 43 / 43 |

Timings are each machine's medians over its runs of this benchmark (Runs), each of which
times the GPU's ensembles 3 times, and the CPU's of up to 1,000 particles. A timing
taken while other processes left its leg less than 90% of the cores it uses (the CPU
leg's ranks, one for the GPU leg's host thread), or while the Mac was warm, is left out
of a median when the machine has a timing without either; † marks a median of such
timings alone, drawn hollow in the plots, where bars span a timing's repeats and runs.
Repeats of the same CPU work on an M4 MacBook Pro in use varied by up to 20%
(2026-12-03), so smaller differences between two timings are within the noise.
<!-- /make_plots:summary -->

![Wall time vs ensemble size](plots/scaling.png)

*Scaling leg. Top: wall time vs ensemble size (log–log). The CPU curve is
near-linear throughout — MPI over particles saturates all cores already at
small ensembles. The GPU curve is almost flat up to ~1,000 markers because
small ensembles under-fill the GPU; once it fills, the GPU scales linearly
too, at a lower slope (6–7× lower on a base M4 in the archived runs). Bottom: the resulting speedup,
labelled at each machine's largest ensemble — the GPU advantage is largest
exactly where the physics needs it, at large Monte Carlo ensembles.*

![Loss fraction vs time](plots/validation.png)

*Validation leg: cumulative loss fraction of 5,000 alphas over 10 ms
(log–log). In the archived M4 runs the float32 GPU curve tracked the
float64 CPU reference across the full trace — same prompt-loss onset,
same shape — ending at 0.84% vs 0.88% (42 vs 44 lost), well inside a ±1σ
Poisson band of ±0.13 percentage points.*

![Metal GPU wall time by machine](plots/gpu_machines.png)

*GPU wall time alone, one line per machine: the direct hardware
comparison, free of each machine's CPU baseline.*

## Physics agreement, marker by marker

<!-- make_plots:physics -->
| Machine | CPU vs GPU | Reference GPU vs GPU | Reference CPU vs CPU |
| --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 6 fates differ (3 / 3), p 1; losses +0% (95% CI -11% to +12%); loss time ×1.002, p 0.35 | reference | reference |
<!-- /make_plots:physics -->

**Reading the change in losses.** The run of 2026-12-05 found +12% (48
lost on the GPU, 43 on the CPU); with the GPU kernel's compensated state
and regrouped particles, which round differently, the GPU now loses 43,
with 6 fates differing. The interval asks
whether another ensemble of markers would show the change; it cannot see
that the orbits are chaotic, so that a marker's fate can flip at rounding
level. The [loss-convergence study](../../studies/loss-convergence/README.md)
measured that: the GPU against itself on a finer field table (48³ against
80³) shows the same +12% on the same markers; at 50,000 markers, nudging
the starting positions by about two float32 ulps flips nearly as many fates
as changing the table (75–89 against 94–99), and every such comparison of
loss counts stays within about ±2%. So the earlier 48-vs-43 difference was
a fluctuation of this size, not evidence that the GPU loses more markers.

Every trace follows the same seeded markers, so `make_plots.py` compares
them one by one (`tooling/analysis/physics_check.py`): each machine's CPU against its GPU,
and each machine's traces against the first machine's. Per comparison:

- **fates differ (a / b):** markers lost in one trace only — chaotic
  orbits near the loss boundary, where roundoff decides. McNemar's exact
  test asks whether they split evenly, i.e. whether one trace
  systematically loses more.
- **losses ±x% (95% CI):** the relative change in the number of markers
  lost, with a paired bootstrap interval over the markers, which lets both
  the number of discordant markers and the number lost vary as they would
  in another ensemble. (An exact interval conditional on the number of
  discordant markers, used until 2026-12-05, could not reach past that
  number over the markers lost, and so understated the uncertainty.)
- **loss time ×r:** the median loss-time ratio of markers lost in both,
  with a Wilcoxon signed-rank test for one trace losing them
  systematically sooner.

Nothing is graded pass or fail: the table reports the numbers, and the
p-values say how unlikely a split or shift that large would be by chance.
With ~44 of 5,000 markers lost, a GPU must lose about 35–40% more than the
CPU before the fate test notices. The confidence interval is the claim the
data support; narrowing it to a few percent needs many more lost markers,
i.e. a larger ensemble or a longer tmax.

The statistical uncertainty dwarfs the run-to-run one: with ~44 losses the
Poisson error is ±15%, so a different seed would move both backends' loss
fractions together by about that much. Conclusions rest on the agreement
between backends, not on the absolute loss fraction.

## Markers at tmax

<!-- make_plots:survivors -->
| Machine | Traces | Paired | s | pitch | energy error |
| --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | CPU vs GPU | 4,954 | shift +3.4e-04 (-9.3e-04 to +1.6e-03); spread ×1.000; KS D 0.008, p 0.99; AD p ≥ 0.25 | shift +7.8e-04 (-3.1e-03 to +4.6e-03); spread ×0.999; KS D 0.009, p 0.99; AD p ≥ 0.25 | median abs 2.5e-03 (CPU) / 2.3e-03 (GPU); shift +8.3e-05 (-1.9e-04 to +3.6e-04) |
<!-- /make_plots:survivors -->

![Radial label, pitch, and energy error at tmax](plots/survivors.png)

*Markers confined at tmax on both backends: flux label, pitch, and energy
error, CPU against GPU.*

The loss comparison above sees only the markers that are lost: a few dozen
here, none at all in some benchmarks. The markers both backends keep to
tmax are compared too (`tooling/analysis/survivors.py`), with no re-run:
`make_plots.py` rebuilds the field and redraws the seeded ensemble as the
legs do, which gives each marker's magnetic moment at its start and the
field strength at its end. Per comparison:

- **s**, the radial label. The Cartesian benchmarks' final states hold no
  flux label, so there the depth inside the plasma boundary stands in (the
  signed distance whose crossing is a loss). The paired mean shift with its
  95% interval, the spread ratio, and the Kolmogorov-Smirnov and
  Anderson-Darling tests. After 10 ms the orbits are chaotic and a marker's
  position on one backend says nothing about its position on the other, so
  read the two-sample tests, which compare distributions; the paired
  interval stays valid, but is no sharper than an unpaired one.
- **pitch** v_par / v0: the same.
- **energy error** (v_par² + 2 μ |B|) / v0² − 1: zero for exact
  guiding-centre motion in a static field, so it measures the integrator.
  Given are each backend's median magnitude and the paired shift of the
  signed error. Errors of the order of the tracing tolerance also confirm
  that the redrawn ensemble is the traced one: any other draw would show
  errors of order one. The SAW benchmarks' waves exchange energy with the
  markers, and there it is not compared.

## Numerical notes

- **Use tol 1e-6 for single precision** (the setting of
  `examples/gpu_boozer_tracing`). A tolerance of 1e-8 sits below float32's
  roundoff floor (machine epsilon ≈ 1.2e-7), so the step controller chases
  rounding noise: the archived tol 1e-8 run
  (`results/archive/2026-10-27_m4/`) shows the same physics but ~2.3×
  longer GPU wall times. The [conservation benchmark](../conservation-qh/README.md)
  measures the same limit against a ground truth.
- **Survivor classification needs a float32-aware margin.** The GPU
  integrates time in float32 and stops at the first step boundary at or
  after tmax, so a survivor can finish exactly on `float32(tmax)` — about
  2.2e-9 *below* the float64 tmax at tmax = 1e-2. The strict 1e-15 margin
  in `compute_loss_fraction` then counts it as lost;
  `tooling.common.snap_survivor_times_inplace` corrects for this before any
  loss accounting. The fix is proposed upstream in
  ColumbiaStellaratorTheory/firm3d#101.
- `comm` is passed to `BoozerRadialInterpolant` only, never also to
  `InterpolatedBoozerField`: the former parallelises over Fourier modes with
  identically sized collectives on every rank, while point-parallelising the
  latter on top of it nests mismatched Allreduces (`MPI_ERR_TRUNCATE`).
