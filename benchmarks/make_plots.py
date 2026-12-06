"""Benchmark plots across machines: CPU (MPI) vs Metal GPU tracing.

Reads every run filed by run_benchmark.py under results/<benchmark>/ and
writes figures per benchmark to plots/<benchmark>/, by kind (tooling/kinds.py):

- loss (this module): scaling.png (wall time vs ensemble size, with a
  speedup panel), validation.png (loss-fraction curves),
  gpu_machines.png (GPU wall time, machine by machine), and survivors.png
  (radial label, pitch, and energy error of the markers confined at tmax)
- conservation (tooling/plotting/conservation.py): p_eta drift against tolerance
  and resolution, and accuracy against tracing time
- collisions (this module): scaling.png and gpu_machines.png as for loss,
  and distributions.png (speed, pitch, and flux label at tmax, against a
  reference run's where its data are here), with the final-state
  comparison of tooling/analysis/collision_stats.py in the tables

The shared encoding, run selection, and comparability rules are in
tooling/plotting/common.py. For loss benchmarks each plotted machine also
gets a marker-by-marker physics check (tooling/analysis/physics_check.py):
its CPU against its GPU, and its traces against the first machine's,
reported as numbers rather than a verdict, and a comparison of the markers
confined in both of its traces at tmax (tooling/analysis/survivors.py),
which carries the glance row when no marker is lost. Prints Markdown
tables per benchmark for the README.

Usage
-----
python make_plots.py [benchmark ...]    (default: every benchmark in results/)
"""

import re
import sys
from html import escape
from textwrap import wrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from tooling import common as bc
from tooling.analysis import collision_stats as cs
from tooling import kinds
from tooling import fingerprints as fp
from tooling import survivor_fields as sf
from tooling.analysis import physics_check as phys
from tooling.analysis import survivors as sv
from tooling.analysis import reference_runs as refs
from tooling.plotting import conservation as plots_conservation
from tooling.plotting.common import (
    ONE_CPU_TIMING,
    ALPHA,
    C_CPU,
    C_GPU,
    C_REFERENCE,
    LINEWIDTH,
    SURFACE,
    TEXT,
    TEXT_2,
    TIMING_NOTE,
    Headline,
    Run,
    Series,
    Tables,
    tol_text,
    add_legend,
    check_comparable,
    headline,
    load_runs,
    select_series,
    mark_timings,
    style_axis,
    timing_cell,
    timings,
    warn,
)

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"


def benchmark_dir(benchmark: str) -> Path:
    """A benchmark's folder of the suite: its config, page (README.md) and plots."""
    return BENCH_DIR / "suite" / benchmark


ARCHIVE = "archive"  # results/archive/ holds runs that are never plotted
LABEL_GAP = 0.08  # minimum vertical spacing of speedup labels, fraction of the axis


def main(names: list[str]) -> None:
    """Plot each requested benchmark (default: all current) and update the pages.

    Each benchmark's tables go into <benchmark>.md and the at-a-glance table
    into README.md, between their make_plots markers (fill_page); all are
    printed as well.
    """
    if names:
        bench_dirs = [RESULTS_DIR / name for name in names]
    else:
        bench_dirs = default_benchmarks(RESULTS_DIR, BENCH_DIR)
    headlines = []
    plotted = set()  # benchmarks whose glance rows this run rewrites
    for bench_dir in bench_dirs:
        filed = load_runs(bench_dir) if bench_dir.is_dir() else []
        runs = current_runs(filed, bench_dir.name)
        if not runs:
            warn(f"{bench_dir.name}: no completed runs of its current workload")
            fill_placeholders(benchmark_dir(bench_dir.name) / "README.md")
            continue
        check_comparable(runs)
        series = select_series(runs)
        if not series:
            warn(f"{bench_dir.name}: no run passed its sanity check")
            continue
        cfg = series[0].run.record["config"]
        outdir = benchmark_dir(bench_dir.name) / "plots"
        outdir.mkdir(parents=True, exist_ok=True)
        tables = PLOTTERS[kinds.kind_of(cfg)](series, cfg, outdir, bench_dir.name)
        headlines.append((bench_dir.name, tables.glance_title, tables.headline))
        plotted.add(bench_dir.name)
        print(f"{bench_dir.name}: {len(series)} machine(s) -> {outdir}\n")
        for table in tables.page.values():
            print(f"{table}\n")
        fill_page(benchmark_dir(bench_dir.name) / "README.md", tables.page)
    if headlines:
        glance = glance_table(headlines)
        if names:  # the other benchmarks keep their rows as last written
            readme = BENCH_DIR / "README.md"
            existing = page_section(readme, "at-a-glance") if readme.exists() else None
            if existing is not None:
                glance = merge_glance(existing, glance, plotted)
        print(f"at a glance:\n\n{glance}\n")
        fill_page(BENCH_DIR / "README.md", {"at-a-glance": glance})
    elif not names:  # nothing of the current suite run yet
        fill_page(BENCH_DIR / "README.md", {"at-a-glance": GLANCE_EMPTY})


def default_benchmarks(results_dir: Path, bench_dir: Path) -> list[Path]:
    """The benchmarks plotted when none are named: every benchmark of the
    suite (a config in bench_dir), run or not, and every results folder but
    the archive (runs of a benchmark no longer in the suite)."""
    names = set(bc.suite_benchmarks(bench_dir / "suite"))
    if results_dir.is_dir():
        names |= {
            d.name for d in results_dir.iterdir() if d.is_dir() and d.name != ARCHIVE
        }
    return [results_dir / name for name in sorted(names)]


# what a page's tables hold until a run of its benchmark's current workload
# is filed
PLACEHOLDER = (
    "*No runs of the current suite yet: see "
    "[Benchmark your Mac](../../README.md#benchmark-your-mac).*"
)
PAGE_MARKER = re.compile(r"<!-- make_plots:([a-z-]+) -->")


def fill_placeholders(path: Path) -> None:
    """Put PLACEHOLDER between every pair of make_plots markers of a page,
    if it exists."""
    if path.exists():
        fill_page(
            path, dict.fromkeys(PAGE_MARKER.findall(path.read_text()), PLACEHOLDER)
        )


def current_runs(runs: list[Run], benchmark: str) -> list[Run]:
    """The runs of the current suite version and of the benchmark's
    workload as its config is now.

    A benchmark keeps its name when its workload changes, and the suite its
    benchmarks when its code does (tooling.common.SUITE_VERSION), so a folder
    can hold runs of earlier workloads or versions: those are left out, with
    a warning that names them for re-running. A benchmark without a config
    (no longer in the suite, plotted by name) is filtered by version only.
    """
    path = bc.config_path(benchmark, BENCH_DIR / "suite")
    want = (
        fp.workload_fingerprints(bc.load_config(path), BENCH_DIR.parent)
        if path.exists()
        else {}
    )
    current = [
        r
        for r in runs
        if r.record.get("suite_version") == bc.SUITE_VERSION
        and all(r.record["fingerprints"][k] == v for k, v in want.items())
    ]
    if stale := [r.folder.name for r in runs if r not in current]:
        warn(
            f"{benchmark}: {len(stale)} run(s) of an earlier suite version or "
            f"workload left out; re-run to replace them: {', '.join(stale)}"
        )
    return current


def fill_page(path: Path, tables: dict[str, str]) -> None:
    """Write each table between its markers in a Markdown page.

    The table named "summary" replaces whatever lies between the lines
    "<!-- make_plots:summary -->" and "<!-- /make_plots:summary -->"; the
    rest of the page is untouched. Missing pages or markers only warn.
    """
    if not path.exists():
        warn(f"{path.name} not found; its tables are printed only")
        return
    text = path.read_text()
    for name, table in tables.items():
        bounds = marker_bounds(text, name)
        if bounds is None:
            markers = f"<!-- make_plots:{name} -->"
            warn(f"{path.name} has no {markers} markers; table printed only")
            continue
        i, j = bounds
        text = f"{text[:i]}\n{table}\n{text[j:]}"
    path.write_text(text)


def page_section(path: Path, name: str) -> str | None:
    """What lies between a page's make_plots markers of ``name``, if any."""
    text = path.read_text()
    bounds = marker_bounds(text, name)
    return None if bounds is None else text[bounds[0] : bounds[1]].strip()


def marker_bounds(text: str, name: str) -> tuple[int, int] | None:
    """Where the text between a page's make_plots markers of ``name`` starts
    and ends, or None without both markers in order."""
    start, end = f"<!-- make_plots:{name} -->", f"<!-- /make_plots:{name} -->"
    i, j = text.find(start), text.find(end)
    return None if i < 0 or j < i else (i + len(start), j)


# The at-a-glance table is HTML, so that a benchmark's cell can span its
# machines' rows (Markdown tables cannot span): one <tbody> per benchmark,
# which merge_glance replaces whole. markdownlint's inline-HTML rule is off
# for the table alone.
GLANCE_COLUMNS = (
    "Benchmark",
    "Machine",
    "Speedup, GPU over CPU",
    "Physics, GPU against CPU",
)
# HTML for its row spans; its rows, like a Markdown table's (exempt from the
# line limit in .markdownlint-cli2.jsonc), cannot be wrapped
GLANCE_OPEN = (
    "<!-- markdownlint-disable MD033 MD013 -->\n<table>\n<thead><tr>"
    + "".join(f"<th>{c}</th>" for c in GLANCE_COLUMNS)
    + "</tr></thead>"
)
GLANCE_CLOSE = "</table>\n<!-- markdownlint-enable MD033 MD013 -->"
GLANCE_BLOCK = re.compile(r"<tbody>.*?</tbody>", re.S)
# the table before any benchmark of the current suite has been run: a block
# with no benchmark link, which merge_glance drops once one has
GLANCE_EMPTY = "\n".join(
    [
        GLANCE_OPEN,
        "<tbody>",
        f'<tr><td colspan="{len(GLANCE_COLUMNS)}">No runs of the current suite yet: '
        'see <a href="#benchmark-your-mac">Benchmark your Mac</a>.</td></tr>',
        "</tbody>",
        GLANCE_CLOSE,
    ]
)
GLANCE_BENCHMARK = re.compile(r'<a href="suite/([^/"]+)/README\.md">')


def glance_table(
    benchmarks: list[tuple[str, str, dict[tuple[str | int, ...], Headline]]],
) -> str:
    """The at-a-glance table: per benchmark, a row per machine that ran it.

    Each benchmark (its name, its title, and its machines' headlines) is a
    block whose linked title spans its machines' rows; each machine's row
    gives its speedup and a physics cell that says what it measures, so a
    new benchmark adds rows rather than columns. Benchmarks keep the order
    given; within one, the machines follow their first run of it.
    """
    blocks = [glance_block(name, title, rows) for name, title, rows in benchmarks]
    return "\n".join([GLANCE_OPEN, *blocks, GLANCE_CLOSE])


def glance_block(
    benchmark: str, title: str, rows: dict[tuple[str | int, ...], Headline]
) -> str:
    """One benchmark's <tbody>: its title, linked to its page, spanning one
    row per machine."""
    machines = sorted(rows.values(), key=lambda h: h.first_run)
    lines = ["<tbody>"]
    for i, h in enumerate(machines):
        head = (
            f'<td rowspan="{len(machines)}"><a href="suite/{benchmark}/README.md">'
            f"{escape(title)}</a></td>"
            if i == 0
            else ""
        )
        cells = "".join(
            f"<td>{escape(c)}</td>" for c in (h.label, h.speedup, h.physics)
        )
        lines.append(f"<tr>{head}{cells}</tr>")
    lines.append("</tbody>")
    return "\n".join(lines)


def merge_glance(existing: str, table: str, named: set[str]) -> str:
    """The at-a-glance table with the named benchmarks' blocks replaced.

    Plotting only some benchmarks must not drop the others' blocks: those
    are kept from ``existing`` (the table as last written), the named ones'
    come from ``table``. Blocks are ordered by benchmark name, as plotting
    every benchmark orders them.
    """
    blocks = {
        name: block
        for block in GLANCE_BLOCK.findall(existing)
        if (name := glance_benchmark(block)) is not None and name not in named
    }
    for block in GLANCE_BLOCK.findall(table):
        if (name := glance_benchmark(block)) is not None:
            blocks[name] = block
    return "\n".join([GLANCE_OPEN, *(blocks[k] for k in sorted(blocks)), GLANCE_CLOSE])


def glance_benchmark(block: str) -> str | None:
    """The benchmark a glance-table block belongs to, or None."""
    m = GLANCE_BENCHMARK.search(block)
    return None if m is None else m.group(1)


def plot_loss(
    series: list[Series], cfg: dict[str, Any], outdir: Path, benchmark: str
) -> Tables:
    """Loss benchmark: physics checks, four figures, tables, and headline.

    A benchmark with a reference run (references/) whose data are on this
    machine also gets its "reference" table.
    """
    traces = [
        (final_states(s.run, "cpu", 5), final_states(s.run, "metal", 5)) for s in series
    ]
    tmax = float(cfg["validation"]["tmax_s"])
    checks = phys.check_machines(traces, tmax)
    ends = sf.survivors(cfg, [x for pair in traces for x in pair], tmax)
    ends_by_machine = list(zip(ends[::2], ends[1::2], strict=True))
    survivors = [sv.compare(cpu, gpu) for cpu, gpu in ends_by_machine]
    scaling_plot(series, cfg, outdir)
    validation_plot(series, cfg, outdir)
    gpu_machines_plot(series, cfg, outdir)
    survivors_plot(series, ends_by_machine, cfg, outdir)
    page = {
        "summary": summary_table(series),
        "physics": phys.table([s.label for s in series], checks),
        "survivors": sv.table(
            [
                (s.label, "CPU", "GPU", c)
                for s, c in zip(series, survivors, strict=True)
            ],
            sf.radial_name(cfg),
        ),
    }
    reference = reference_data(cfg, benchmark)
    if reference is not None:
        page["reference"] = refs.table(
            *reference,
            [s.label for s in series],
            traces,
            float(cfg["validation"]["tmax_s"]),
        )
    return Tables(
        page=page,
        headline=dict(
            headline(s, *loss_glance_cells(s, check, survivor, cfg))
            for s, check, survivor in zip(series, checks, survivors, strict=True)
        ),
        glance_title=cfg.get("glance_title", "Alpha losses"),
    )


def loss_glance_cells(
    s: Series,
    check: phys.MachineCheck,
    survivor: sv.SurvivorComparison,
    cfg: dict[str, Any],
) -> tuple[str, str]:
    """A machine's speedup and physics cells of a loss benchmark's glance row.

    The speedup is the validation ensemble's, which the cell names; the
    physics is the GPU's change in markers lost against the CPU, with its
    95% interval, or, when neither backend lost any, the comparison of
    their markers at tmax (``survivor``). The row's title is the config's
    ``glance_title`` ("Alpha losses" for configs written before the key
    existed).
    """
    b = check.backends
    if b.lost_none:
        return (
            validation_speedup(s),
            "no marker lost on either backend; "
            + sv.glance(survivor, sf.radial_name(cfg, short=True)),
        )
    lo, hi = b.loss_change_ci
    return (
        validation_speedup(s),
        f"markers lost {b.loss_change:+.0%} (95% CI {lo:+.0%} to {hi:+.0%})",
    )


def validation_speedup(s: Series) -> str:
    """A machine's validation-ensemble speedup, naming the ensemble and,
    when the machine has several runs, how many its medians are over, and
    when its CPU time is a single timing, that it is (ONE_CPU_TIMING); †
    when a timing in it is a median of busy or warm timings alone."""
    v_cpu, v_gpu = s.run.cpu["validation"], s.run.metal["validation"]
    runs = f", {s.runs} runs" if s.runs > 1 else ""
    if timings(v_cpu) == 1:
        runs += f", {ONE_CPU_TIMING}"
    flagged = "†" if v_cpu.get("flagged") or v_gpu.get("flagged") else ""
    return (
        f"{v_cpu['wall_s'] / v_gpu['wall_s']:.1f}×{flagged} "
        f"({ensemble_text(v_cpu)}{runs})"
    )


def ensemble_text(workload: dict[str, Any]) -> str:
    """An ensemble as tables name it: particles × tracing time."""
    return f"{workload['nparticles']:,} × {workload['tmax_s'] * 1e3:g} ms"


def final_states(run: Run, leg: str, ncols: int | None = None) -> np.ndarray:
    """Validation final states of leg "cpu" or "metal", first ncols columns.

    A loss benchmark reads (t, s, theta, zeta, vpar), ncols 5: CPU legs traced
    under shear Alfven waves before 2026-12-01 also filed the perturbed
    integrator's time state as a sixth column, column 0 to rounding. A
    collisional one reads all six, (t, s, theta, zeta, vpar, v).
    """
    states = np.load(bc.final_states_path(run.folder / f"{leg}.json"))["final_states"]
    return states if ncols is None else states[:, :ncols]


def reference_data(
    cfg: dict[str, Any], benchmark: str
) -> tuple[refs.Reference, refs.ReferenceTraces] | None:
    """The benchmark's reference run and its validation particles, if here.

    None when no reference run covers the benchmark, or when its data are
    not on this machine; the latter warns, since the page's reference
    comparison then stays as last written.
    """
    ref = refs.reference_for(benchmark, refs.load_references(BENCH_DIR / "references"))
    if ref is None:
        return None
    data = refs.load_traces(ref, benchmark, int(cfg["validation"]["nparticles"]))
    if data is None:
        warn(
            f"{benchmark}: {ref.name}'s data are not in {ref.data_dir}; "
            "the page's reference comparison is left as last written"
        )
        return None
    return ref, data


# histogram bins per panel of distributions.png
DISTRIBUTION_BINS = 60
# what distributions.png's panels show, by collision_stats.VARIABLES key
DISTRIBUTION_AXES = {
    "v": "speed at tmax, v / v0",
    "xi": "pitch at tmax, v_par / v",
    "s": "flux label at tmax, s",
}


def plot_collisions(
    series: list[Series], cfg: dict[str, Any], outdir: Path, benchmark: str
) -> Tables:
    """Collisional benchmark: three figures, tables, and headline.

    The traces are compared in distribution (tooling/analysis/collision_stats.py): each
    machine's CPU against its GPU, and, where the benchmark's reference run
    has data on this machine, the reference against each.
    """
    tmax = float(cfg["validation"]["tmax_s"])
    v0 = bc.particle(cfg).velocity
    traces = [
        (final_states(s.run, "cpu"), final_states(s.run, "metal")) for s in series
    ]
    reference = reference_data(cfg, benchmark)
    # the reference's final states once: a Cartesian file's s is mapped
    ref_states = (
        None if reference is None else reference_final_states(reference[1], cfg)
    )
    scaling_plot(series, cfg, outdir)
    gpu_machines_plot(series, cfg, outdir)
    distributions_plot(series, traces, reference, ref_states, cfg, outdir)
    backends = [cs.compare(cpu, gpu, tmax, v0) for cpu, gpu in traces]
    biased = [
        biased_speedup_note(s, c, cfg)
        for s, c in zip(series, backends, strict=True)
        if speeds_differ(c)
    ]
    page = {
        "summary": "\n\n".join([summary_table(series), *biased]),
        "distributions": comparison_table(
            [(s.label, "CPU vs GPU", c) for s, c in zip(series, backends, strict=True)]
        ),
    }
    # per machine, its GPU against the reference run (for the glance row)
    against_reference: list[tuple[str, cs.FinalStateComparison] | None]
    against_reference = [None] * len(series)
    if reference is not None and ref_states is not None:
        ref, data = reference
        lab = f"{ref.label} double"
        rows = []
        for i, (s, (cpu, gpu)) in enumerate(zip(series, traces, strict=True)):
            gpu_vs_ref = cs.compare(ref_states, gpu, tmax, v0)
            rows.append(
                (s.label, f"{lab} vs CPU", cs.compare(ref_states, cpu, tmax, v0))
            )
            rows.append((s.label, f"{lab} vs GPU", gpu_vs_ref))
            against_reference[i] = (ref.label, gpu_vs_ref)
        note = refs.reference_note(ref, data, len(ref_states))
        page["reference"] = f"{comparison_table(rows)}\n\n{note}"
    return Tables(
        page=page,
        headline=dict(
            headline(s, *collision_glance_cells(s, c, r, cfg))
            for s, c, r in zip(series, backends, against_reference, strict=True)
        ),
        glance_title=cfg.get("glance_title", "Collisional alphas"),
    )


def reference_final_states(
    data: refs.ReferenceTraces, cfg: dict[str, Any]
) -> np.ndarray:
    """A collisional reference's (n, 6) final states, as the legs file them.

    A Cartesian file's end points get their s from the benchmark's flux
    label, mapped from its equilibrium as the Cartesian leg maps it (some
    seconds to build).
    """
    if data.coordinates != "cartesian":
        return data.collisional_final_states()
    from tooling import cartesian as cart  # simsopt and scipy, Cartesian only

    bri, bfield = bc.build_field(cfg)
    return data.collisional_final_states(cart.flux_label(bfield, bri.nfp))


def comparison_table(rows: list[tuple[str, str, cs.FinalStateComparison]]) -> str:
    """Markdown table of final-state comparisons, one row per pair of traces.

    Each row names the machine, which traces it compares (a against b), and
    the particles confined in both; each variable's cell is
    tooling.analysis.collision_stats.describe's.
    """
    header = " | ".join(cs.VARIABLES.values())
    lines = [
        f"| Machine | Traces | Paired | {header} |",
        "| --- | --- | --- | " + " | ".join("---" for _ in cs.VARIABLES) + " |",
    ]
    for machine, traces, c in rows:
        cells = " | ".join(cs.describe(c.variables[key]) for key in cs.VARIABLES)
        lines.append(f"| {machine} | {traces} | {c.n_paired:,} | {cells} |")
    return "\n".join(lines)


def collision_glance_cells(
    s: Series,
    c: cs.FinalStateComparison,
    against_reference: tuple[str, cs.FinalStateComparison] | None,
    cfg: dict[str, Any],
) -> tuple[str, str]:
    """A machine's speedup and physics cells of a collisional glance row.

    The speedup is the validation ensemble's, flagged as not like for
    like when the CPU and GPU mean speeds at tmax differ (speeds_differ);
    the physics is the GPU's paired shift in mean speed at tmax against the
    CPU, with its interval, and against the reference run's trace
    (``against_reference``: its label and the comparison) where its data
    are here. The second shift tells a GPU fault (off from both) from a CPU
    that differs from both GPUs.
    """
    shifts = [("CPU", c)]
    if against_reference is not None:
        shifts.append(against_reference)
    physics = "; ".join(
        f"vs {label} {speed_shift(comparison)}" for label, comparison in shifts
    )
    speedup = validation_speedup(s)
    if speeds_differ(c):
        speedup += (
            f"; not like for like: at tol {tolerance_text(cfg)} the CPU and GPU "
            "mean speeds at tmax differ (see page)"
        )
    return speedup, f"mean speed at tmax {physics}"


def speeds_differ(c: cs.FinalStateComparison) -> bool:
    """Whether two traces' mean speeds at tmax differ: the paired shift's
    interval excludes zero."""
    lo, hi = c.variables["v"].mean_shift_ci
    return lo > 0.0 or hi < 0.0


def biased_speedup_note(
    s: Series, c: cs.FinalStateComparison, cfg: dict[str, Any]
) -> str:
    """The note under a collisional summary table for a machine whose CPU
    and GPU mean speeds at tmax differ: its speedups compare tracers that,
    at this setting, do not trace the same physics."""
    note = (
        f"**Speedup not like for like** on {s.label}: at tol "
        f"{tolerance_text(cfg)}, the GPU's mean speed at tmax differs from the "
        f"CPU's by {speed_shift(c)}, beyond the sampling noise, so at this "
        "setting the two backends do not trace the same physics. The text "
        "below says why, where it is known."
    )
    return "\n".join(wrap(note, refs.PROSE_WIDTH, break_on_hyphens=False))


def speed_shift(c: cs.FinalStateComparison) -> str:
    """The paired shift in mean speed, in birth speeds, with its interval."""
    speed = c.variables["v"]
    lo, hi = speed.mean_shift_ci
    return f"{speed.mean_shift:+.1e} v0 ({cs.CONFIDENCE:.0%} CI {lo:+.1e} to {hi:+.1e})"


def distributions_plot(
    series: list[Series],
    traces: list[tuple[np.ndarray, np.ndarray]],
    reference: tuple[refs.Reference, refs.ReferenceTraces] | None,
    ref_states: np.ndarray | None,
    cfg: dict[str, Any],
    outdir: Path,
) -> None:
    """Histograms of speed, pitch, and flux label at tmax, confined particles.

    One panel per variable; CPU and GPU per machine, and the reference
    run's trace (its final states, ref_states) where its data are here.
    """
    tmax = float(cfg["validation"]["tmax_s"])
    v0 = bc.particle(cfg).velocity
    curves = []  # (final states, colour, line style)
    for s, (cpu, gpu) in zip(series, traces, strict=True):
        curves += [(cpu, C_CPU, s.linestyle), (gpu, C_GPU, s.linestyle)]
    extra: tuple[tuple[Line2D, str], ...] = ()
    if reference is not None and ref_states is not None:
        ref, _ = reference
        curves.append((ref_states, C_REFERENCE, "-"))
        extra = (
            (
                Line2D([], [], color=C_REFERENCE, linewidth=LINEWIDTH),
                f"{ref.label}, float64 (reference run)",
            ),
        )
    variables = [
        cs.final_variables(states[~bc.lost_mask(states[:, 0], tmax)], v0)
        for states, _, _ in curves
    ]
    histogram_figure(
        series,
        [(v, color, style) for v, (_, color, style) in zip(variables, curves)],
        DISTRIBUTION_AXES,
        f"Final states of {cfg['validation']['nparticles']:,} markers, "
        f"confined at tmax\n{workload(cfg, tmax)}",
        outdir / "distributions.png",
        extra,
    )


# |energy error| below this is drawn at it in survivors.png: far below any
# tracer's error, and keeps an exact zero off a log axis
ENERGY_ERROR_FLOOR = 1e-12


def survivors_plot(
    series: list[Series],
    ends: list[tuple[sv.Survivors, sv.Survivors]],
    cfg: dict[str, Any],
    outdir: Path,
) -> None:
    """Histograms of radial label, pitch, and energy error at tmax, of the
    markers confined in both of a machine's traces; no energy panel where
    the energy is not conserved (waves)."""
    axes = {
        "radial": f"radial label at tmax, {sf.radial_name(cfg)}",
        "pitch": "pitch at tmax, v_par / v0",
    }
    if ends[0][0].energy_error is not None:
        axes["energy"] = "energy error at tmax, log10 |dE / E|"
    curves = []
    for s, (cpu, gpu) in zip(series, ends, strict=True):
        both = cpu.confined & gpu.confined
        for trace, color in ((cpu, C_CPU), (gpu, C_GPU)):
            variables = {"radial": trace.radial[both], "pitch": trace.pitch[both]}
            if trace.energy_error is not None:
                variables["energy"] = np.log10(
                    np.maximum(np.abs(trace.energy_error[both]), ENERGY_ERROR_FLOOR)
                )
            curves.append((variables, color, s.linestyle))
    tmax = float(cfg["validation"]["tmax_s"])
    histogram_figure(
        series,
        curves,
        axes,
        f"Markers confined at tmax on both backends, of "
        f"{cfg['validation']['nparticles']:,}\n{workload(cfg, tmax)}",
        outdir / "survivors.png",
    )


def histogram_figure(
    series: list[Series],
    curves: list[tuple[dict[str, np.ndarray], str, str]],
    axes_labels: dict[str, str],
    title: str,
    path: Path,
    extra: tuple[tuple[Line2D, str], ...] = (),
) -> None:
    """One step-histogram panel per variable (axes_labels: key -> x label),
    a curve per (variables, colour, line style), the legend below."""
    fig, axes = plt.subplots(
        1,
        len(axes_labels),
        figsize=(3.6 * len(axes_labels), 4.6),
        layout="constrained",
        facecolor=SURFACE,
    )
    for ax, (key, xlabel) in zip(axes, axes_labels.items(), strict=True):
        pooled = np.concatenate([v[key] for v, _, _ in curves])
        bins = np.linspace(pooled.min(), pooled.max(), DISTRIBUTION_BINS + 1)
        for v, color, linestyle in curves:
            ax.hist(
                v[key],
                bins=bins,
                density=True,
                histtype="step",
                color=color,
                linestyle=linestyle,
                linewidth=LINEWIDTH,
                alpha=ALPHA,
            )
        ax.set_xlabel(xlabel, color=TEXT, fontsize=10)
        style_axis(ax)
    axes[0].set_ylabel("probability density", color=TEXT, fontsize=10)
    fig.suptitle(title, color=TEXT, fontsize=11, x=0.0, ha="left")
    add_legend(fig, series, extra_backends=extra)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def scaling_plot(series: list[Series], cfg: dict[str, Any], outdir: Path) -> None:
    """Wall time vs ensemble size, CPU and GPU, with a speedup panel below."""
    fig, (ax, ax2) = plt.subplots(
        2,
        1,
        figsize=(7.2, 7.8),
        height_ratios=[2.4, 1.0],
        sharex=True,
        layout="constrained",
        facecolor=SURFACE,
    )
    finals = []  # (n, speedup) at each machine's largest ensemble
    for s in series:
        n, t_cpu, t_gpu = scaling_arrays(s.run)
        line = {"linestyle": s.linestyle, "linewidth": LINEWIDTH, "alpha": ALPHA}
        ax.loglog(n, t_cpu, marker="o", color=C_CPU, **line)
        ax.loglog(n, t_gpu, marker="s", color=C_GPU, **line)
        mark_timings(ax, n, t_cpu, s.run.cpu["scaling"], "o", C_CPU)
        mark_timings(ax, n, t_gpu, s.run.metal["scaling"], "s", C_GPU)
        speedup = t_cpu / t_gpu
        ax2.semilogx(n, speedup, marker="o", color=TEXT_2, **line)
        finals.append((n[-1], speedup[-1]))
    ax.set_ylabel("wall time [s]", color=TEXT, fontsize=10)
    ax.set_title(
        "Wall time vs ensemble size\n" + workload(cfg, cfg["tracing"]["tmax_s"]),
        color=TEXT,
        fontsize=11,
        loc="left",
    )
    ax2.set_xlabel("Monte Carlo samples", color=TEXT, fontsize=10)
    ax2.set_ylabel("speedup, CPU / GPU", color=TEXT, fontsize=10)
    ax2.set_ylim(0, 1.25 * max(y for _, y in finals))
    ax2.margins(x=0.1)
    label_final_speedups(ax2, finals)
    for a in (ax, ax2):
        style_axis(a)
    add_legend(fig, series, backend_markers=True)
    fig.savefig(outdir / "scaling.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def validation_plot(series: list[Series], cfg: dict[str, Any], outdir: Path) -> None:
    """Loss-fraction curves of the validation ensemble, CPU vs GPU."""
    fig, ax = plt.subplots(figsize=(7.2, 6.0), layout="constrained", facecolor=SURFACE)
    for s in series:
        line = {"linestyle": s.linestyle, "linewidth": LINEWIDTH, "alpha": ALPHA}
        for leg, color in ((s.run.cpu, C_CPU), (s.run.metal, C_GPU)):
            v = leg["validation"]
            ax.loglog(v["loss_times_s"], v["loss_fraction"], color=color, **line)
    val = cfg["validation"]
    if not any(
        max(leg["validation"]["loss_fraction"], default=0.0) > 0.0
        for s in series
        for leg in (s.run.cpu, s.run.metal)
    ):
        # a log axis has nothing to draw: say so rather than show empty axes
        ax.set_yscale("linear")
        ax.set_ylim(-0.05, 1.0)
        ax.text(
            0.5,
            0.5,
            f"no marker lost before tmax ({val['tmax_s'] * 1e3:g} ms)\n"
            "on any machine or backend",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color=TEXT_2,
            fontsize=11,
        )
    ax.set_xlabel("time [s]", color=TEXT, fontsize=10)
    ax.set_ylabel("fraction of lost particles", color=TEXT, fontsize=10)
    ax.set_title(
        f"Loss fraction, {val['nparticles']:,} markers\n"
        + workload(cfg, val["tmax_s"]),
        color=TEXT,
        fontsize=11,
        loc="left",
    )
    style_axis(ax)
    add_legend(fig, series, backend_markers=False)
    fig.savefig(outdir / "validation.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def gpu_machines_plot(series: list[Series], cfg: dict[str, Any], outdir: Path) -> None:
    """Metal GPU wall time vs ensemble size, one line per machine."""
    fig, ax = plt.subplots(figsize=(7.2, 5.6), layout="constrained", facecolor=SURFACE)
    for s in series:
        n, _, t_gpu = scaling_arrays(s.run)
        ax.loglog(
            n,
            t_gpu,
            marker="s",
            color=C_GPU,
            linestyle=s.linestyle,
            linewidth=LINEWIDTH,
            alpha=ALPHA,
        )
        mark_timings(ax, n, t_gpu, s.run.metal["scaling"], "s", C_GPU)
    ax.set_xlabel("Monte Carlo samples", color=TEXT, fontsize=10)
    ax.set_ylabel("Metal GPU wall time [s]", color=TEXT, fontsize=10)
    ax.set_title(
        "Metal GPU wall time by machine\n" + workload(cfg, cfg["tracing"]["tmax_s"]),
        color=TEXT,
        fontsize=11,
        loc="left",
    )
    style_axis(ax)
    add_legend(fig, series, backends=False)
    fig.savefig(outdir / "gpu_machines.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def summary_table(series: list[Series]) -> str:
    """Markdown table of each machine's headline numbers, its timings the
    medians over its runs, followed by TIMING_NOTE."""
    first = series[0].run
    big = ensemble_text(first.cpu["scaling"][-1])
    valid = ensemble_text(first.cpu["validation"])
    rows = [
        f"| Machine | Runs | CPU ranks | {big}: CPU / GPU | Speedup "
        f"| {valid}: CPU / GPU | Speedup | Lost, CPU / GPU |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in series:
        c_big, g_big = s.run.cpu["scaling"][-1], s.run.metal["scaling"][-1]
        c_val, g_val = s.run.cpu["validation"], s.run.metal["validation"]

        def ratio(c: dict, g: dict) -> str:
            return f"{c['wall_s'] / g['wall_s']:.1f}×"

        rows.append(
            f"| {s.label} | {s.runs} | {s.run.record['mpi_ranks']} "
            f"| {timing_cell(c_big)} / {timing_cell(g_big)} "
            f"| {ratio(c_big, g_big)} "
            f"| {timing_cell(c_val)} / {timing_cell(g_val)} "
            f"| {ratio(c_val, g_val)} "
            f"| {c_val['n_lost']} / {g_val['n_lost']} |"
        )
    return "\n".join(rows) + f"\n\n{TIMING_NOTE}"


def label_final_speedups(ax: Axes, finals: list[tuple[float, float]]) -> None:
    """Label each machine's final speedup, nudging labels apart to never overlap."""
    gap = LABEL_GAP * ax.get_ylim()[1]
    previous = -np.inf
    for x, y in sorted(finals, key=lambda p: p[1]):
        y_text = max(y, previous + gap)
        previous = y_text
        ax.annotate(
            f"{y:.1f}×",
            (x, y),
            xytext=(x * 1.12, y_text),
            ha="left",
            va="center",
            color=TEXT,
            fontsize=9,
        )


def scaling_arrays(run: Run) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ensemble sizes and CPU and GPU wall times [s] of a run's scaling leg."""
    n = np.array([r["nparticles"] for r in run.cpu["scaling"]])
    t_cpu = np.array([r["wall_s"] for r in run.cpu["scaling"]])
    t_gpu = np.array([r["wall_s"] for r in run.metal["scaling"]])
    return n, t_cpu, t_gpu


def workload(cfg: dict[str, Any], tmax_s: float) -> str:
    """Two-line description of a workload, for plot titles."""
    res = cfg["interpolation"]["resolution"]
    return (
        f"{cfg['description']}\n"
        f"tmax = {tmax_s * 1e3:g} ms · tol {tolerance_text(cfg)} · {res}³ field table"
    )


def tolerance_text(cfg: dict[str, Any]) -> str:
    """The tracing tolerance, once, or by leg where the legs' differ."""
    cpu_tol, gpu_tol = (bc.tracing_tol(cfg, leg) for leg in ("cpu", "metal"))
    if cpu_tol == gpu_tol:
        return tol_text(cpu_tol)
    return f"{tol_text(cpu_tol)} CPU, {tol_text(gpu_tol)} GPU"


# each kind's plotter: (series, cfg, outdir, benchmark) -> Tables
PLOTTERS: dict[str, Callable[[list[Series], dict[str, Any], Path, str], Tables]] = {
    "loss": plot_loss,
    "cartesian": plot_loss,
    "trajectories": plot_loss,
    "cartesian_trajectories": plot_loss,
    "collisions": plot_collisions,
    "cartesian_collisions": plot_collisions,
    "conservation": lambda series, cfg, outdir, _: plots_conservation.plot(
        series, cfg, outdir
    ),
}


if __name__ == "__main__":
    main(sys.argv[1:])
