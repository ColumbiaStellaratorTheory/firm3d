# CPU vs Metal GPU tracing benchmarks

FIRM3D's production MPI CPU tracer (float64) against the new Metal GPU
backend (float32), on Apple-Silicon Macs and on identical physics. Each
benchmark asks two questions: how much faster is the GPU than all CPU
cores of the same Mac combined, and is its physics output the same? Runs
from every contributor's Mac are filed here and plotted together.

## At a glance

<!-- make_plots:at-a-glance -->
<!-- markdownlint-disable MD033 MD013 -->
<table>
<thead><tr><th>Benchmark</th><th>Machine</th><th>Speedup, GPU over CPU</th><th>Physics, GPU against CPU</th></tr></thead>
<tbody>
<tr><td rowspan="1"><a href="suite/alpha-loss-wistell-a/README.md">Alpha losses</a></td><td>MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1</td><td>12.0× (5,000 × 10 ms, 2 runs)</td><td>markers lost +0% (95% CI -11% to +12%)</td></tr>
</tbody>
<tbody>
<tr><td rowspan="1"><a href="suite/conservation-qh/README.md">Conservation</a></td><td>MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1</td><td>3.7× at the GPU&#x27;s best (1.4× with builds)</td><td>best median drift 1.7e-07 CPU, 3.5e-07 GPU</td></tr>
</tbody>
<tbody>
<tr><td rowspan="1"><a href="suite/upstream-boozer-collisional/README.md">Upstream Boozer collisional</a></td><td>MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1</td><td>25.1× (10,000 × 10 ms, 2 runs); not like for like: at tol 1e-6 the CPU and GPU mean speeds at tmax differ (see page)</td><td>mean speed at tmax vs CPU -5.7e-04 v0 (95% CI -8.4e-04 to -3.1e-04); vs CUDA +2.1e-04 v0 (95% CI -5.1e-05 to +4.6e-04)</td></tr>
</tbody>
<tbody>
<tr><td rowspan="1"><a href="suite/upstream-boozer-collisional-tight/README.md">Upstream Boozer collisional, tight tolerance</a></td><td>MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1</td><td>46.1× (10,000 × 10 ms, 2 runs)</td><td>mean speed at tmax vs CPU -5.4e-05 v0 (95% CI -3.1e-04 to +2.0e-04)</td></tr>
</tbody>
<tbody>
<tr><td rowspan="1"><a href="suite/upstream-boozer-finitebeta/README.md">Upstream Boozer finite-beta</a></td><td>MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1</td><td>49.8× (10,000 × 10 ms, 2 runs)</td><td>markers lost +1% (95% CI -4% to +6%)</td></tr>
</tbody>
<tbody>
<tr><td rowspan="1"><a href="suite/upstream-boozer-trajectories/README.md">Upstream Boozer trajectories</a></td><td>MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1</td><td>8.5× (10,000 × 1 ms, 2 runs)</td><td>markers lost +2% (95% CI -6% to +12%)</td></tr>
</tbody>
<tbody>
<tr><td rowspan="1"><a href="suite/upstream-boozer-trajectories-float32-tol/README.md">Upstream Boozer trajectories, float32 tolerance</a></td><td>MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1</td><td>9.7× (10,000 × 1 ms, 2 runs)</td><td>markers lost +1% (95% CI -7% to +11%)</td></tr>
</tbody>
<tbody>
<tr><td rowspan="1"><a href="suite/upstream-boozer-vacuum/README.md">Upstream Boozer vacuum</a></td><td>MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1</td><td>37.2× (10,000 × 10 ms, 2 runs)</td><td>markers lost -2% (95% CI -7% to +3%)</td></tr>
</tbody>
<tbody>
<tr><td rowspan="1"><a href="suite/upstream-cartesian/README.md">Upstream Cartesian</a></td><td>MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1</td><td>10.4× (10,000 × 10 ms, 2 runs)</td><td>no marker lost on either backend; survivors at tmax: depth KS p 0.35, pitch KS p 0.97; energy error, median abs, CPU 5.1e-04, GPU 1.7e-03</td></tr>
</tbody>
<tbody>
<tr><td rowspan="1"><a href="suite/upstream-cartesian-collisional/README.md">Upstream Cartesian collisional</a></td><td>MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1</td><td>8.8× (10,000 × 10 ms, 2 runs); not like for like: at tol 1e-6 the CPU and GPU mean speeds at tmax differ (see page)</td><td>mean speed at tmax vs CPU +1.3e-03 v0 (95% CI +1.1e-03 to +1.6e-03); vs CUDA +1.7e-04 v0 (95% CI -8.4e-05 to +4.2e-04)</td></tr>
</tbody>
<tbody>
<tr><td rowspan="1"><a href="suite/upstream-cartesian-collisional-tight/README.md">Upstream Cartesian collisional, tight tolerance</a></td><td>MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1</td><td>7.9× (10,000 × 10 ms, 2 runs)</td><td>mean speed at tmax vs CPU +2.0e-04 v0 (95% CI -5.7e-05 to +4.5e-04)</td></tr>
</tbody>
<tbody>
<tr><td rowspan="1"><a href="suite/upstream-cartesian-trajectories/README.md">Upstream Cartesian trajectories</a></td><td>MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1</td><td>1.9× (1,000 × 0.1 ms, 2 runs)</td><td>no marker lost on either backend; survivors at tmax: depth KS p 1, pitch KS p 1; energy error, median abs, CPU 3.1e-07, GPU 5.3e-07</td></tr>
</tbody>
<tbody>
<tr><td rowspan="1"><a href="suite/upstream-cartesian-trajectories-float32-tol/README.md">Upstream Cartesian trajectories, float32 tolerance</a></td><td>MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1</td><td>1.9× (1,000 × 0.1 ms, 2 runs)</td><td>no marker lost on either backend; survivors at tmax: depth KS p 1, pitch KS p 1; energy error, median abs, CPU 3.1e-07, GPU 1.0e-06</td></tr>
</tbody>
<tbody>
<tr><td rowspan="1"><a href="suite/upstream-saw/README.md">Upstream SAW</a></td><td>MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1</td><td>70.1× (10,000 × 10 ms, 2 runs)</td><td>markers lost +1% (95% CI -4% to +6%)</td></tr>
</tbody>
<tbody>
<tr><td rowspan="1"><a href="suite/upstream-saw-nok/README.md">Upstream SAW no-K</a></td><td>MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core · 16 GB · macOS 27.2.1</td><td>92.5× (10,000 × 10 ms, 2 runs)</td><td>markers lost -6% (95% CI -9% to -2%)</td></tr>
</tbody>
</table>
<!-- markdownlint-enable MD033 MD013 -->
<!-- /make_plots:at-a-glance -->

An overview of what has been run, and on which machines: each benchmark
spans one row per machine that has run it (its runs that passed the
sanity check, each timing the median over them). The full data are on each
benchmark's page and in the
technical report. Speedups are wall-time ratios, CPU (MPI,
one rank per physical core) over GPU, for the workload in brackets; a CPU
leg capped below that by memory is marked, since fewer ranks flatter the
GPU. For the loss benchmarks, the physics is the GPU's change in markers
lost relative to the CPU, with its 95% interval; their pages compare the
markers one by one. Chaotic orbits flip some markers' fates at rounding
level, which that interval does not see: the
[loss-convergence study](studies/loss-convergence/README.md) finds
differences of about ±12% on ~45 lost markers between GPU runs that differ
only in field-table resolution, so alpha-loss's +12% of 2026-12-05 (+0% now)
is within it. Where neither backend lost a marker, it is the
comparison of the markers at tmax instead: the two-sample KS p of their
radial label and pitch, and each backend's median energy error. For
conservation, it is each backend's best median drift of a conserved
momentum, normalised as on the
[conservation page](suite/conservation-qh/README.md); "with builds" charges each
backend's one-off field build to a single trace, the worst case. For the
collisional benchmarks, it is the paired shift in mean speed at tmax;
where the CPU's and GPU's mean speeds differ, the speedup is marked "not
like for like", since the backends then do not trace the same physics. At
upstream's tolerance, 1e-6, they do not: the integrators' energy errors
differ between the backends. The Boozer example's tight-tolerance variant
removes that error, and its speedup compares like with like.
"1 CPU timing" marks a speedup whose CPU time was measured once: each run
times the CPU's large ensembles once, and single CPU timings varied by up
to 20% between repeats, so a further run on that Mac firms it up.

**The CPU baseline is upstream firm3d's tracer as it stands, not the
fastest CPU code possible.** Profiling found about 40–50% of a CPU rank's
time goes to allocating temporary arrays inside its field evaluation
rather than to the physics, more in the shear-Alfvén-wave benchmarks
([profiling report](../docs/metal/profiling-2026-12.md)). Against a CPU
path without that overhead the speedups would be smaller, by an estimate
not yet measured: roughly 40–50% of the tables' figures for the SAW
examples and 50–60% for the Boozer vacuum example. Quote them with that
caveat.

## Benchmarks

| Benchmark | What it measures |
| --- | --- |
| [Alpha losses in Wistell-A](suite/alpha-loss-wistell-a/README.md) | speed and loss statistics |
| [p_η conservation, QH field](suite/conservation-qh/README.md) | accuracy against a ground truth |
| [Upstream's Boozer vacuum example](suite/upstream-boozer-vacuum/README.md) | speed and loss statistics |
| [Upstream's Boozer finite-beta example](suite/upstream-boozer-finitebeta/README.md) | speed and loss statistics |
| [Upstream's shear-Alfven-wave example](suite/upstream-saw/README.md) | speed and loss statistics |
| [Upstream's shear-Alfven-wave no-K example](suite/upstream-saw-nok/README.md) | speed and loss statistics |
| [Upstream's Boozer collisional example](suite/upstream-boozer-collisional/README.md) | speed and final-state distributions |
| [Upstream's Boozer collisional example, tight tolerance](suite/upstream-boozer-collisional-tight/README.md) | the same, with energy-conserving tolerances |
| [Upstream's Cartesian example](suite/upstream-cartesian/README.md) | speed and loss statistics, coil field |
| [Upstream's Cartesian collisional example](suite/upstream-cartesian-collisional/README.md) | speed and final-state distributions, coil field |
| [Upstream's Cartesian collisional example, tight tolerance](suite/upstream-cartesian-collisional-tight/README.md) | the same, with energy-conserving tolerances |
| [Upstream's Boozer trajectory example](suite/upstream-boozer-trajectories/README.md) | speed and loss statistics, trajectories saved |
| [Upstream's Cartesian trajectory example](suite/upstream-cartesian-trajectories/README.md) | speed and loss statistics, trajectories saved, coil field |
| [Upstream's Boozer trajectory example, float32 tolerance](suite/upstream-boozer-trajectories-float32-tol/README.md) | the same, Metal at 1e-7 |
| [Upstream's Cartesian trajectory example, float32 tolerance](suite/upstream-cartesian-trajectories-float32-tol/README.md) | the same, Metal at 1e-7 |

The upstream ones copy the workloads of upstream firm3d's GPU examples, all
nine of them: the seven its GPU CI runs as regression tests, so that Metal is
measured on the cases upstream checks its CUDA backend on, and the two that
save trajectories.

All of them pin the traced particle in their config, rather than take it
from firm3d, whose alpha mass changed on 2026-10-31.

Studies go deeper on one question than a benchmark, outside
`run_benchmark.py --all`:

| Study | Question |
| --- | --- |
| [Loss convergence](studies/loss-convergence/README.md) | which error source (field resolution, tolerance, float32) sets the CPU-vs-GPU loss difference |
| [Outside code](studies/outside-code/README.md) | does a code sharing none of FIRM3D's code (SIMPLE, then ASCOT5) lose the same markers |
| [saw-nok fresh sample](studies/saw-nok-fresh-sample/README.md) | is upstream-saw-nok's CPU-vs-GPU loss difference sample scatter (20,000 other alphas) |

The machine label in every table and legend reads: model (identifier) ·
chip · CPU cores (performance + efficiency) · GPU cores · memory · macOS.
In the figures, colour is the backend (blue CPU, orange GPU) and line
style the machine (solid, dashed, dotted, dash-dot, in order of each
machine's first run); lines are semi-transparent so coincident curves show
through. Each machine is drawn from its runs that passed the run-time
sanity check: its traces from the latest, each timing the median over its
runs, with bars spanning them (see
[Reproducibility and noise](#reproducibility-and-noise)).

## Benchmark your Mac

Contributions from any M-series Mac are welcome.

**1. Install** (about 3 minutes; asks before installing anything with
Homebrew):

```sh
git clone https://github.com/neildhir/firm3d_metal.git
cd firm3d_metal
bash install/macOS/install_firm3d_metal.sh
```

**2. Run the benchmarks.** Plug in the power adapter, quit other apps
(browsers, chat, IDEs: the CPU legs need most of a 16 GB Mac's memory), and
leave the machine alone until they finish. Run the whole suite, one
benchmark after another with a cooling pause between them (about 3½ hours
on a base M4 MacBook Pro, longer on fewer cores), or any benchmarks by name ([the suite](suite/README.md) lists them):

```sh
cd benchmarks
../.venv/bin/python run_benchmark.py --all --tag <you>
../.venv/bin/python run_benchmark.py upstream-saw conservation-qh --tag <you>
```

where `<you>` is your GitHub handle. The checks below run once, before the
first benchmark; a benchmark that fails does not stop the others, and the
run ends by listing any that failed. Each run refuses to start on
battery, in Low Power Mode, on a stale build or one with OpenMP (re-run the
install script for either), or with uncommitted changes,
and ends by printing your numbers and either "Sanity check passed" or why
not. A failed run must not be submitted: report it instead. One failure is
handled for you: on macOS 26 and later, a process can die at random on an
assertion in macOS's own memory allocator (`err == VM_RECLAIM_SUCCESS` in
its crash report), and a leg killed that way is run once more and the
rerun recorded; its results are unaffected. Each CPU leg runs one MPI rank
per core, fewer on a Mac whose memory cannot hold that many (so a Mac's
runs of a benchmark always use the same ranks). If the memory free as a
leg starts cannot hold its ranks, that benchmark is skipped with a message
to close apps, the others run, and the run ends with the command to run
the skipped ones again.

**3. Submit** — see [Submitting a run](#submitting-a-run).

## Submitting a run

Results reach this repository by pull request.

1. Fork `neildhir/firm3d_metal` on GitHub, then add your fork as a remote:
   `git remote add fork https://github.com/<you>/firm3d_metal.git`.
2. Commit **only your run folders**, on a branch:

   ```sh
   git switch -c results/<you>
   git add benchmarks/results/*/<your-run-folders>
   git commit -m "chore: add <chip> benchmark runs"
   git push fork results/<you>
   ```

3. Open a pull request into **`neildhir/firm3d_metal`**, branch `master`.
   Check the base repository before submitting: this fork is itself a
   fork of `ColumbiaStellaratorTheory/firm3d`, and GitHub's pull-request
   form can pre-select that upstream repository instead, which would
   send the unfinished Metal work there. Either open this pre-filled
   link, with your handle in place of `<you>`:

   ```text
   https://github.com/neildhir/firm3d_metal/compare/master...<you>:results/<you>
   ```

   or use the GitHub CLI, which names the target explicitly:

   ```sh
   gh pr create --repo neildhir/firm3d_metal --base master \
       --head <you>:results/<you>
   ```

Rules that keep pull requests conflict-free:

- **Never commit the figures (`suite/*/plots/`) or the Markdown pages.**
  The maintainer regenerates both after merging with `python make_plots.py`, which
  redraws every figure and rewrites the tables in these pages, so
  contributions never collide.
- Never edit another run's folder, and delete any `*.incomplete` folder
  (a crashed run) rather than submitting it.
- Re-running on the same machine is welcome, and the more useful the
  noisier your timings: each timing on the pages is the median over a
  machine's runs (with the same number of CPU ranks, Metal sources and
  macOS version, since each macOS release brings a new Metal shader
  compiler), so repeat runs firm it up.

No GitHub account? Zip the run folders and send them to the maintainer.

## Reproducibility and noise

- **Physics results are deterministic.** Seeds fix the markers, and each
  marker integrates independently (no cross-particle coupling, no
  order-dependent reductions on either backend), so re-running a
  benchmark reproduces its results bit for bit on both backends (checked
  on the M4: loss final states and all 160,000 conservation drifts) — on
  the CPU side independently of the number of ranks.
- **Wall times are the noisy part, and macOS's thermal state does not
  see it.** Back-to-back M4 runs agreed to ~1% on the 3-minute loss
  validation leg, but short legs swung by up to 15% (CPU, 10,000 markers ×
  1 ms: 37.7 s, then 32.0 s) and CPU conservation tracing at 64³ by up to
  2×, all with the thermal state "nominal". On an M4 MacBook Pro in use
  (2026-12-03), repeats of the same CPU tracing varied by up to 20%, and a
  macOS background service alone (`knowledgeconstructiond`) kept a whole
  core busy for minutes at a time. The run order is fixed (CPU, 60 s
  cool-down, GPU), and **every timing records the conditions it was taken
  in**: the mean number of cores that other processes kept busy over it
  (read from every process's CPU time just before and after, which the
  load average cannot give: it counts the benchmark's own ranks and lags
  a minute) and the thermal state at its end. A timing is *busy* when
  other processes left its leg less than 90% of the cores it uses (the CPU
  leg's ranks; one for the GPU leg's host thread, whose GPU contention is
  not measured), *warm* when the thermal state was not nominal. **Each
  run times the GPU's ensembles and conservation cells, and the CPU's
  ensembles of up to 1,000 particles, three times**, in rounds (every
  ensemble once, then the repeats again in the same order) so that a
  drift in the Mac's speed over a leg reaches every ensemble alike; the
  CPU's larger ensembles are timed once, as repeating them would add
  hours. Each timing on the pages is the **median over a machine's
  runs and their repeats**, leaving out busy and warm timings when the
  machine has others; a median of such timings alone is marked † and
  drawn hollow. **Treat differences between single CPU timings of more
  than 1,000 particles under ~20% as noise** until a machine has repeat
  runs. Fanless machines
  (MacBook Air) throttle under sustained load; that is a property of the
  machine, not noise, which is why the chassis is in the label.
- **The run-time sanity check catches broken installs, not subtle
  physics.** It compares CPU and GPU loosely (loss counts within 3σ;
  conservation drifts within 10× where float32 resolves the tolerance).
  Claims about physics rest on each benchmark page's own comparisons.
- **Comparability is enforced.** Every run records the fingerprint of its
  workload (the config, but for its `execution` section, which says how
  the legs run, and the input files). A benchmark keeps its name when its
  workload changes: `make_plots.py` plots only the runs whose fingerprint
  matches the config as it is now, and names the stale ones in a warning,
  so changing a workload means re-running it. Every run also records the
  suite's version (`SUITE_VERSION` in `tooling/common.py`), raised with any
  change that could move results or timings (the Metal kernel or wrapper,
  the tracers, the timed parts of the legs), and only the current
  version's runs are plotted. The Metal sources' fingerprint, a hash of
  the kernel and wrapper files, is recorded as well, and `make_plots.py`
  warns when plotted runs differ in it: the check on a version bump
  forgotten. `run_benchmark.py` refuses to run
  with any `FIRM3D_METAL_*` debug variable set (`FIRM3D_METAL_FAST_MATH`
  would shift trajectories at roundoff level).

## Files

```text
benchmarks/
├── README.md            this page
├── run_benchmark.py     the one command: checks, both legs, filing
├── make_plots.py        figures and page tables from every run
├── suite/               the benchmarks, one folder each (suite/README.md describes them)
│   └── <benchmark>/
│       ├── config.yaml  its workload (and its kind)
│       ├── README.md    its page, tables filled in by make_plots.py
│       └── plots/       its figures, written by make_plots.py
├── results/             filed runs: results/<benchmark>/<run>/, and archive/
├── references/          runs of other codes (upstream's CUDA) that pages compare with
├── studies/             deeper questions, run by hand: studies/<study>/{config.yaml,README.md,results/}
└── tooling/             the Python package behind the two commands
    ├── legs/            the CPU and Metal leg of each kind, run as modules
    ├── common.py        configs, fields, sampling, the loss driver, results files
    ├── collisions.py, conservation.py, cartesian.py   shared code of those kinds
    ├── kinds.py         per kind: legs, config sections, sanity check, summary
    ├── machine.py       hardware fingerprint and run conditions
    ├── fingerprints.py  hashes of a run's workload and Metal code
    ├── analysis/        marker-by-marker and distribution comparisons, reference runs
    ├── convergence/     the loss-convergence study: config, one run, report
    ├── outside/         the outside-code study: SIMPLE inputs and outputs, comparisons
    └── plotting/        shared figure style; the conservation kind's figures
```

Input files named in a config (equilibria, coils, eigenvectors) are paths
relative to the repository root. The reference runs' data stay off the
repository (`references/` says where they are).

A run folder holds `run.json` (machine, conditions, fingerprints, sanity
check), `cpu.json` and `metal.json` (per-backend results), and per-marker
data in `cpu_*.npz` and `metal_*.npz`.

The tooling has its own tests, which run in seconds on synthetic runs:
`../.venv/bin/python -m pytest ../tests/benchmarks` from this directory.

To run a leg by hand (for profiling, say), run its module from this
directory, e.g.

```sh
../.venv/bin/python -m tooling.legs.metal_loss \
    suite/alpha-loss-wistell-a/config.yaml metal.json
mpiexec -n <physical cores> ../.venv/bin/python -m mpi4py -m tooling.legs.cpu_loss \
    suite/alpha-loss-wistell-a/config.yaml cpu.json
```

Always launch an MPI script through `python -m mpi4py`: it converts an
uncaught exception on one rank into `MPI_Abort`, where a plain script would
leave the other ranks deadlocked in their next collective.
