# Benchmark: upstream's Cartesian collisional example, tight tolerance

[← All benchmarks](../../README.md)

The workload of [upstream's Cartesian collisional example](../upstream-cartesian-collisional/README.md),
unchanged but for the tolerance: both tracers run at 1e-7, the loosest of
1e-6, 1e-7 and 1e-8 at which each one's energy error falls well below what
the comparison resolves, instead of upstream's 1e-6.

At 1e-6 the orbit integration alone changes the alphas' energy: with the
collisions switched off, 1,200 alphas of [upstream's Cartesian example](../upstream-cartesian/README.md),
in the same coil field, end 10 ms at a mean v / v0 of 1 + 5.9e-4 on the CPU
and 1 + 2.1e-3 on Metal (2026-12-06). The difference between the two is the
+1.3e-3 v0 speed gap the paired comparison resolves at upstream's
tolerance. With collisions off:

| Tolerance | CPU, mean v / v0 − 1 | Metal, mean v / v0 − 1 |
| --- | --- | --- |
| 1e-6 | +5.9e-4 | +2.1e-3 |
| 1e-7 | +1.2e-5 | −1.8e-5 |
| 1e-8 | −1.4e-5 | −2.2e-5 |

At 1e-7 both are far below the paired interval's half-width (about
2.5e-4), and 1e-8 is no better (on Metal, float32's floor). So here the
final states compare the collision operators themselves, and, unlike the
[Boozer variant](../upstream-boozer-collisional-tight/README.md), at
matched tolerance.

Upstream's CUDA run traced at 1e-6, so it is no reference for this
benchmark.

## Results

<!-- make_plots:summary -->
| Machine | Runs | CPU ranks | 5,000 × 10 ms: CPU / GPU | Speedup | 10,000 × 10 ms: CPU / GPU | Speedup | Lost, CPU / GPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 1 | 7 | 123.1 s / 16.2 s | 7.6× | 245.7 s / 31.5 s | 7.8× | 2 / 8 |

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

*Scaling leg: wall time against ensemble size (log–log), and the speedup.*

![Final-state distributions](plots/distributions.png)

*Validation leg: speed, pitch and flux label at 10 ms of the alphas
confined until then, per backend.*

![Metal GPU wall time by machine](plots/gpu_machines.png)

*GPU wall time alone, one line per machine.*

## Physics agreement, in distribution

As on [upstream's page](../upstream-cartesian-collisional/README.md#physics-agreement-in-distribution):
paired mean shift with its 95% interval, spread ratio, KS and
Anderson–Darling, over the alphas confined in both traces.

<!-- make_plots:distributions -->
| Machine | Traces | Paired | v / v0 | pitch | s |
| --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | CPU vs GPU | 9,990 | shift +2.0e-04 (-5.7e-05 to +4.5e-04); spread ×1.005; KS D 0.017, p 0.1; AD p 0.13 | shift -5.8e-04 (-3.5e-03 to +2.4e-03); spread ×0.999; KS D 0.008, p 0.93; AD p ≥ 0.25 | shift +1.8e-04 (-8.7e-04 to +1.2e-03); spread ×0.996; KS D 0.007, p 0.97; AD p ≥ 0.25 |
<!-- /make_plots:distributions -->
