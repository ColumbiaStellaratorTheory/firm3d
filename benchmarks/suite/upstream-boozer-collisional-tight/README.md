# Benchmark: upstream's Boozer collisional example, tight tolerance

[← All benchmarks](../../README.md)

The workload of [upstream's Boozer collisional example](../upstream-boozer-collisional/README.md),
unchanged but for the tolerance: each tracer runs at the loosest of 1e-6,
1e-7 and 1e-8 at which its energy error falls well below what the
comparison resolves, 1e-8 on the CPU and 1e-7 on Metal, instead of
upstream's 1e-6.

At 1e-6, the orbit integration loses energy: with the collisions switched
off, 1,000 of these alphas end 10 ms at a mean v / v0 of 1 − 4.2e-3 on the
CPU and 1 − 4.9e-3 on Metal. That error adds about a tenth to the
slowing-down, and the CPU and GPU integrators differ by 6e-4 v0, which is
the whole speed gap the paired comparison resolves there. With collisions
off (2026-12-01 and 02, 1,000 alphas, standard error about 4e-5):

| Tolerance | CPU, mean v / v0 − 1 | Metal, mean v / v0 − 1 |
| --- | --- | --- |
| 1e-6 | −4.2e-3 | −4.9e-3 |
| 1e-7 | −2.1e-4 | −2.0e-5 |
| 1e-8 | −5.8e-5 | +1.6e-4 (float32's floor) |

At 1e-7 the CPU still loses 2.1e-4 v0, about the half-width of the paired
interval below (2.5e-4), so it would bias the comparison by as much as it
resolves; at 1e-8 it loses a quarter of that. So here the final states
compare the collision operators themselves. The speedup is at this
accuracy, not at matched tolerance: both at 1e-7, the CPU would be faster
than here (not measured on the full workload), and the speedup smaller,
with the CPU's energy error ten times Metal's.

Upstream's CUDA run traced at 1e-6, so it is no reference for this
benchmark.

## Results

<!-- make_plots:summary -->
| Machine | Runs | CPU ranks | 5,000 × 10 ms: CPU / GPU | Speedup | 10,000 × 10 ms: CPU / GPU | Speedup | Lost, CPU / GPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 1 | 10 | 334.2 s / 10.5 s | 31.8× | 667.2 s / 18.8 s | 35.5× | 0 / 0 |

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

As on [upstream's page](../upstream-boozer-collisional/README.md#physics-agreement-in-distribution):
paired mean shift with its 95% interval, spread ratio, KS and
Anderson–Darling, over the alphas confined in both traces.

<!-- make_plots:distributions -->
| Machine | Traces | Paired | v / v0 | pitch | s |
| --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | CPU vs GPU | 10,000 | shift -6.4e-05 (-3.1e-04 to +1.9e-04); spread ×1.010; KS D 0.014, p 0.27; AD p ≥ 0.25 | shift +2.7e-03 (-2.0e-04 to +5.6e-03); spread ×0.999; KS D 0.011, p 0.59; AD p ≥ 0.25 | shift -1.9e-04 (-1.1e-03 to +7.0e-04); spread ×0.997; KS D 0.005, p 1; AD p ≥ 0.25 |
<!-- /make_plots:distributions -->

In the runs archived on 2026-12-03 (M4, 2026-12-02), the CPU and Metal collision operators agree in
every variable: Metal minus CPU in speed is −6.4e-5 v0, its interval
straddling zero, ten times tighter than the 5.8e-4 gap at upstream's
tolerance, with KS and Anderson–Darling finding nothing. Both slow the
alphas by 3.51% in 10 ms.

Set alpha by alpha against these traces, the runs at 1e-6 end slower by
3.9e-3 v0 (CPU), 4.4e-3 v0 (Metal) and 4.6e-3 v0 (upstream's CUDA run,
whose first 10,000 alphas are these), each to ±3.1e-4 or better: the
integration error at upstream's tolerance, measured on the full ensemble.
It makes the CUDA run's slowing 3.97% instead of 3.51%, about an eighth too
much.
