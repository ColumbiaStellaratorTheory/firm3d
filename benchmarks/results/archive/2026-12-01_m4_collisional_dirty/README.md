# First collisional run on the M4 (2026-12-01), from uncommitted code

One run of `upstream-boozer-collisional` on the M4 (Mac16,1, 10-core GPU):

- `upstream-boozer-collisional/2026-12-01-2029_Mac16-1_M4-10gpu_neildhir`

It was launched with `--allow-dirty` before the benchmark kind was
committed (`run.json` records commit `8418496b`, dirty), and a few seconds
of unit tests ran during its CPU scaling leg, so its CPU timings may be
slightly high. The rerun from the committed code, on an idle machine,
(`2026-12-01-2049`) replaces it; this one is kept as the first measurement
and never plotted. The rerun's final states are bitwise this run's, on both
legs; only the CPU timings differ (validation leg 198.6 s there, 209.9 s
here).
In it, Metal's mean speed at 10 ms lay within noise of upstream's CUDA run
(+2.0e-4 v0), while the CPU tracer's lay above both (by 5.8e-4 v0 against
Metal, 7.8e-4 against CUDA).
