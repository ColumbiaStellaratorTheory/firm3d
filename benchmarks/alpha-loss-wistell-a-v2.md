# Benchmark: alpha losses in Wistell-A (v2)

[← All benchmarks](README.md)

The workload of [alpha losses in Wistell-A](alpha-loss-wistell-a.md), with
the traced alpha particle pinned in `alpha-loss-wistell-a-v2.yaml` rather
than taken from firm3d. Upstream firm3d changed the alpha's mass on
2026-10-31, from two proton plus two neutron masses to the measured alpha
mass, 0.76% lighter, which shifts every orbit; this benchmark traces the
new mass. The question, set-up, method and numerical notes are those on the
first benchmark's page.

## Results

<!-- make_plots:summary -->
| Machine | CPU ranks | 10,000 × 1 ms: CPU / GPU | Speedup | 5,000 × 10 ms: CPU / GPU | Speedup | Lost, CPU / GPU |
| --- | --- | --- | --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 10 | 32.8 s / 2.3 s | 14.2× | 162.8 s / 12.7 s | 12.8× | 43 / 48 |
| MacBook Pro (MacBookPro18,3) · Apple M1 Pro · CPU 10 (8P+2E) · GPU 14-core · 32 GB · macOS 26.6.2 | 10 | 36.1 s / 4.0 s | 9.1× | 181.4 s / 21.7 s | 8.4× | 43 / 47 |
<!-- /make_plots:summary -->

![Wall time vs ensemble size](plots/alpha-loss-wistell-a-v2/scaling.png)

*Scaling leg: wall time against ensemble size (log–log), and the speedup.*

![Loss fraction vs time](plots/alpha-loss-wistell-a-v2/validation.png)

*Validation leg: cumulative loss fraction of 5,000 alphas over 10 ms.*

![Metal GPU wall time by machine](plots/alpha-loss-wistell-a-v2/gpu_machines.png)

*GPU wall time alone, one line per machine.*

## Physics agreement, marker by marker

<!-- make_plots:physics -->
| Machine | CPU vs GPU | Reference GPU vs GPU | Reference CPU vs CPU |
| --- | --- | --- | --- |
| MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1 | 7 fates differ (1 / 6), p 0.12; losses +12% (95% CI -3% to +16%); loss time ×1.001, p 0.38 | reference | reference |
| MacBook Pro (MacBookPro18,3) · Apple M1 Pro · CPU 10 (8P+2E) · GPU 14-core · 32 GB · macOS 26.6.2 | 10 fates differ (3 / 7), p 0.34; losses +9% (95% CI -7% to +20%); loss time ×1.002, p 0.0026 | 9 fates differ (5 / 4), p 1; losses -2% (95% CI -14% to +11%); loss time ×1.000, p 0.96 | identical |
<!-- /make_plots:physics -->

The comparisons are those described on the
[first benchmark's page](alpha-loss-wistell-a.md#physics-agreement-marker-by-marker).
