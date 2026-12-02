# Benchmark: upstream's Boozer collisional example, tight tolerance

[← All benchmarks](README.md)

The workload of [upstream's Boozer collisional example](upstream-boozer-collisional.md),
unchanged but for the tolerance: each tracer runs at the loosest tolerance
at which it conserves energy, 1e-8 on the CPU and 1e-7 on Metal, instead of
upstream's 1e-6.

At 1e-6, the orbit integration loses energy: with the collisions switched
off, 1,000 of these alphas end 10 ms at a mean v / v0 of 1 − 4.2e-3 on the
CPU and 1 − 4.9e-3 on Metal. That error adds about a tenth to the
slowing-down, and the CPU and GPU integrators differ by 6e-4 v0, which is
the whole speed gap the paired comparison resolves there. At 1e-8 (CPU) and
1e-7 (Metal) the collisionless loss falls to 5.8e-5 and 2.0e-5 v0
(2026-12-01). So here the final states compare the collision operators
themselves, and the speedup is at matched accuracy rather than matched
tolerance.

Upstream's CUDA run traced at 1e-6, so it is no reference for this
benchmark.

## Results

<!-- make_plots:summary -->
<!-- /make_plots:summary -->

![Wall time vs ensemble size](plots/upstream-boozer-collisional-tight/scaling.png)

*Scaling leg: wall time against ensemble size (log–log), and the speedup.*

![Final-state distributions](plots/upstream-boozer-collisional-tight/distributions.png)

*Validation leg: speed, pitch and flux label at 10 ms of the alphas
confined until then, per backend.*

![Metal GPU wall time by machine](plots/upstream-boozer-collisional-tight/gpu_machines.png)

*GPU wall time alone, one line per machine.*

## Physics agreement, in distribution

As on [upstream's page](upstream-boozer-collisional.md#physics-agreement-in-distribution):
paired mean shift with its 95% interval, spread ratio, KS and
Anderson–Darling, over the alphas confined in both traces.

<!-- make_plots:distributions -->
<!-- /make_plots:distributions -->
