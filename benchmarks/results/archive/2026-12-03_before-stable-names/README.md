# Runs and plots filed before the suite's stable names (archived 2026-12-03)

Every run filed up to 2026-12-03, with the plots made from them, kept for the
record. None will be plotted again:

- they were made with Metal code that has since changed (the clock's
  compensated sum and the Cartesian collision port, among others), so every
  benchmark is re-run from one code version before results are published;
- two benchmarks were renamed back to stable names:
  `alpha-loss-wistell-a-v2` is now `alpha-loss-wistell-a`, and
  `conservation-qh-v2` is now `conservation-qh`. The `-v2` configs pinned the
  traced particle after firm3d's alpha mass changed (2026-10-31), which the
  original configs took from firm3d; the original configs' runs
  (`alpha-loss-wistell-a/`, `conservation-qh/` here) traced the older mass up
  to 2026-11-13.

From now on a benchmark keeps its name when its workload changes: each run
records its config's fingerprint, and `make_plots.py` plots only the runs
whose fingerprint matches the current config.

Folders are as filed: one per benchmark, one per run inside it, and `plots/`
with the figures as they were (the M4 runs under the tag `neildhir`, the
M1 Pro runs under `mczek`).
