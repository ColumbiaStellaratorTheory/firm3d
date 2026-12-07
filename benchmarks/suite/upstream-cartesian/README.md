# Benchmark: upstream's Cartesian example

[← All benchmarks](../../README.md)

The workload of upstream firm3d's `examples/gpu_cartesian_tracing`, one of
the seven examples upstream's GPU CI runs as a regression test
(`.github/scripts/run_gpu_tests.sh`), with its benchmark settings: alphas in
the field of the ATEN coil set (`coils.curves_22_7_21`, the
stellarator-symmetric half of 40 coils, by Biot–Savart), interpolated on a
cylindrical grid of 16 radial points, traced in Cartesian coordinates at
tolerance 1e-6 for 10 ms from the s = 0.3 surface of `wout_aten_rescaled.nc`,
and lost when they cross its plasma boundary. The CPU leg is firm3d's
double-precision Cartesian tracer (`firm3d.field.cartesian_collisions`
without collisions, added in this fork): simsopt's guiding-centre tracer,
ported, with simsopt's loss test on the boundary classifier's distance.
Upstream firm3d has no CPU tracer in Cartesian coordinates: its Cartesian GPU
tests check the GPU's field and derivatives against the CPU's, and its single
precision against its double. With collisions off this CPU tracer runs about
twice as fast as simsopt's own, so the speedup is against the faster CPU
baseline. The Metal leg is the Metal Cartesian kernel in single precision,
with the field and the boundary's distance function tabulated from the same
interpolant.

Upstream traces 100,000 alphas; this benchmark traces up to 10,000. Its
alphas are drawn as upstream's are (points of the launch surface, by
rejection on its area element, then uniform parallel speeds), but from a
seeded generator: upstream's example does not seed it, so its run cannot be
reproduced particle by particle, and it is compared with here in summary
only. The example takes simsopt's alpha mass (2 m_p + 2 m_n), and so does
this benchmark.

## Results

<!-- make_plots:summary -->
| Machine | Runs | CPU ranks | 5,000 × 10 ms: CPU / GPU | Speedup | 10,000 × 10 ms: CPU / GPU | Speedup | Lost, CPU / GPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 2 | 10 | 58.7 s / 6.1 s | 9.6× | 117.5 s / 11.3 s | 10.4× | 0 / 0 |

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

![Loss fraction vs time](plots/validation.png)

*Validation leg: cumulative loss fraction of 10,000 alphas over 10 ms.*

![Metal GPU wall time by machine](plots/gpu_machines.png)

*GPU wall time alone, one line per machine.*

## Physics agreement, marker by marker

<!-- make_plots:physics -->
| Machine | CPU vs GPU | Reference GPU vs GPU | Reference CPU vs CPU |
| --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | no marker lost in either trace | reference | reference |
<!-- /make_plots:physics -->

The comparisons are those described on the
[first benchmark's page](../alpha-loss-wistell-a/README.md#physics-agreement-marker-by-marker).
Upstream's own run lost none of its 100,000 alphas in 10 ms, in double or
single precision, so expect few or no losses here: agreement then shows
mostly as both legs losing none.

## Markers at tmax

<!-- make_plots:survivors -->
| Machine | Traces | Paired | depth inside boundary [m] | pitch | energy error |
| --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | CPU vs GPU | 10,000 | shift -2.3e-03 (-5.3e-03 to +7.0e-04); spread ×0.997; KS D 0.013, p 0.35; AD p ≥ 0.25 | shift +4.4e-04 (-2.9e-03 to +3.8e-03); spread ×1.004; KS D 0.007, p 0.97; AD p ≥ 0.25 | median abs 5.1e-04 (CPU) / 1.7e-03 (GPU); shift +3.1e-03 (+3.0e-03 to +3.2e-03) |
<!-- /make_plots:survivors -->

![Radial label, pitch, and energy error at tmax](plots/survivors.png)

*Markers confined at tmax on both backends: depth inside the boundary, pitch, and energy error, CPU against GPU.*

The markers both backends keep to tmax are compared as described on the
[first benchmark's page](../alpha-loss-wistell-a/README.md#markers-at-tmax).
No marker is lost here, so this comparison is the physics check, and
the at-a-glance table reports it. The radial label is the depth inside
the plasma boundary: the final states are Cartesian and hold no flux
label.

## Upstream's CUDA run, for reference

One run of the example on NERSC Perlmutter (NVIDIA A100 80 GB,
`FIRM3D_GPU_BENCHMARK=1`, firm3d branch `full-orbit` at `15b55288`):

| 100,000 alphas × 10 ms | Lost | Tracing time |
| --- | --- | --- |
| CUDA, double | 0% | 26.4 s |
| CUDA, single | 0% | 17.5 s |

Its alphas were drawn unseeded, so they are not this benchmark's: compare
loss fractions and times, not particles.
