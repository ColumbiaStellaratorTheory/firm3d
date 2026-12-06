# Benchmark: upstream's Boozer collisional example

[← All benchmarks](../../README.md)

The workload of upstream firm3d's `examples/gpu_boozer_collisional_tracing`,
one of the examples upstream's GPU CI runs as a regression test
(`.github/scripts/run_gpu_tests.sh`): fusion-birth alphas in the ATEN
vacuum field (`wout_aten_rescaled.nc`, transformed by booz_xform as the
example does), a 15³ table of the interpolated field, tolerance 1e-6,
10 ms, with Monte Carlo Coulomb collisions on deuterium, tritium (each half
of n_e) and electrons: n_e = 10²⁰ m⁻³ (1 − s⁵), T = 11.5 keV (1 − s).
Upstream traces 100,000 alphas; this benchmark traces up to 10,000, the
first of upstream's: their start positions are bitwise upstream's, their
parallel speeds agree to the last bit.

The Metal backend traces collisions in float32, with the kick's constants
precomputed in double and each increment summed before it is added to the
state ([design and measurement](../../../docs/metal/collisions.md)). The CPU
traces in double.

## Results

<!-- make_plots:summary -->
| Machine | Runs | CPU ranks | 5,000 × 10 ms: CPU / GPU | Speedup | 10,000 × 10 ms: CPU / GPU | Speedup | Lost, CPU / GPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 1 | 10 | 96.4 s / 5.4 s | 17.8× | 192.9 s / 10.0 s | 19.2× | 1 / 1 |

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
speed at tmax differs from the CPU's by -5.8e-04 v0 (95% CI -8.4e-04 to
-3.2e-04), beyond the sampling noise, so at this setting the two backends do
not trace the same physics. The text below says why, where it is known.
<!-- /make_plots:summary -->

**This speedup is at upstream's tolerance, 1e-6, which biases the
physics.** At 1e-6 the orbit integration does not conserve energy, and the
CPU's and GPU's integrators err differently: in the first full run
(2026-12-05), the GPU's alphas end 5.8e-4 v0 slower than the CPU's, 95%
interval −8.4e-4 to −3.2e-4, an integration gap, not a collisional one
(below). Metal agrees with upstream's CUDA run within its interval. The
[tight-tolerance variant](../upstream-boozer-collisional-tight/README.md)
removes the bias (−6.4e-5 v0, interval straddling zero); its speedup is the
one at matched physics.

![Wall time vs ensemble size](plots/scaling.png)

*Scaling leg: wall time against ensemble size (log–log), and the speedup.*

![Final-state distributions](plots/distributions.png)

*Validation leg: speed, pitch and flux label at 10 ms of the alphas
confined until then, per backend.*

![Metal GPU wall time by machine](plots/gpu_machines.png)

*GPU wall time alone, one line per machine.*

## Physics agreement, in distribution

The tracers draw their kicks from different random generators (mt19937_64
on the CPU, Philox streams on the GPUs), so their traces of one alpha
differ, and losses (a handful in 10,000) carry little signal. The
comparison is of the speed v / v0, the pitch v_par / v and the flux label s
at 10 ms, over the alphas confined in both traces (`tooling/analysis/collision_stats.py`):

- **shift**: the paired mean difference, second trace minus first, with
  its 95% interval. All traces start from the same alphas, so differencing
  alpha by alpha removes the spread that comes from where they start (the
  slowing differs from surface to surface), resolving shifts far below the
  spread of the ensemble;
- **spread**: the ratio of standard deviations, second over first;
- **KS**: two-sample Kolmogorov–Smirnov D and p, sensitive in the bulk;
- **AD**: k-sample Anderson–Darling p, sensitive in the tails, as scipy's
  table resolves it (0.001 to 0.25).

Nothing is graded: the numbers say how far apart the traces are, and the
p-values how unlikely chance alone makes that.

<!-- make_plots:distributions -->
| Machine | Traces | Paired | v / v0 | pitch | s |
| --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | CPU vs GPU | 9,998 | shift -5.8e-04 (-8.4e-04 to -3.2e-04); spread ×0.989; KS D 0.021, p 0.022; AD p 0.012 | shift +4.8e-04 (-2.5e-03 to +3.4e-03); spread ×0.998; KS D 0.008, p 0.91; AD p ≥ 0.25 | shift -2.8e-04 (-1.2e-03 to +6.3e-04); spread ×0.994; KS D 0.008, p 0.94; AD p ≥ 0.25 |
<!-- /make_plots:distributions -->

## Upstream's CUDA run, for reference

One run of the example on NERSC Perlmutter (NVIDIA A100 80 GB,
`FIRM3D_GPU_BENCHMARK=1`, firm3d branch `full-orbit` at `15b55288`),
collisions traced in double, as upstream's GPU always traces them:

| 100,000 alphas × 10 ms | Lost | Tracing time |
| --- | --- | --- |
| CUDA, double | 0.033% | 20.7 s |

Its first 10,000 alphas are this benchmark's, so each machine's traces can
be set against upstream's with the comparison above.

<!-- make_plots:reference -->
| Machine | Traces | Paired | v / v0 | pitch | s |
| --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | CUDA double vs CPU | 9,997 | shift +7.8e-04 (+5.2e-04 to +1.0e-03); spread ×1.015; KS D 0.025, p 0.0037; AD p ≤ 0.001 | shift -3.7e-04 (-3.4e-03 to +2.6e-03); spread ×1.002; KS D 0.007, p 0.97; AD p ≥ 0.25 | shift +2.5e-04 (-6.8e-04 to +1.2e-03); spread ×1.002; KS D 0.006, p 1; AD p ≥ 0.25 |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | CUDA double vs GPU | 9,997 | shift +2.0e-04 (-5.9e-05 to +4.5e-04); spread ×1.005; KS D 0.013, p 0.42; AD p ≥ 0.25 | shift -1.9e-05 (-3.0e-03 to +2.9e-03); spread ×1.000; KS D 0.006, p 0.99; AD p ≥ 0.25 | shift +1.3e-05 (-9.1e-04 to +9.4e-04); spread ×0.997; KS D 0.008, p 0.93; AD p ≥ 0.25 |

Reference: the first 10,000 particles of
`gpu_boozer_collisional_tracing_particle_data.csv` (sha256 `fb646cd9ef13`),
upstream firm3d's GPU examples on NERSC Perlmutter (NVIDIA A100 80 GB,
FIRM3D_GPU_BENCHMARK=1, 100,000 alphas), firm3d branch full-orbit at
15b55288, each traced in double and in single precision (collisional
examples in double only).
<!-- /make_plots:reference -->

In the runs archived on 2026-12-03 (M4, 2026-12-01), the Metal and CUDA traces agree in
every variable, the speed included (Metal minus CUDA +2.0e-4 v0, interval
straddling zero). The CPU tracer is the one apart: it slows the alphas less
than both GPUs, by 5.8e-4 v0 against Metal and 7.8e-4 v0 against CUDA,
about 1.5% of the 4% they slow by in 10 ms, with intervals clear of zero
and KS and Anderson–Darling agreeing. Pitch and flux label agree between
all three. So the gap in the CPU-vs-GPU row above is between upstream's
CPU and GPU tracers, which Metal follows, not a Metal fault.

Its cause is the orbit integration, not the collisions (measured
2026-12-01, 1,000 of these alphas over 10 ms, so to about ±3e-4 v0). With
the collisions switched off, the speed should stay v0, but at tolerance
1e-6 every tracer loses energy: mean v / v0 − 1 is −4.2e-3 on the CPU and
−4.9e-3 on Metal, mostly in passing alphas and most near the axis. Alpha
by alpha, the CPU keeps 6.3e-4 (±2.6e-4) v0 more than Metal, which is the
whole collisional gap (5.8e-4 ± 2.6e-4). Tighter tolerances remove the
loss: −5.8e-5 on the CPU at 1e-8, −2.0e-5 on Metal at 1e-7. The same error
inflates the slowing itself: with collisions, the CPU's alphas slow by
3.92% at 1e-6 and 3.55% at 1e-8, so about a tenth of the slowing in
upstream's example at its tolerance, the CUDA run's included, is
integration error.

Upstream's data are not in this repository, so only the maintainer can
regenerate this comparison; `references/perlmutter-a100.yaml` says
which run it is.
