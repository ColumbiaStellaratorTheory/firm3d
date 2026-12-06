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
*No runs of the current suite yet: see [Benchmark your Mac](../../README.md#benchmark-your-mac).*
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
*No runs of the current suite yet: see [Benchmark your Mac](../../README.md#benchmark-your-mac).*
<!-- /make_plots:distributions -->
