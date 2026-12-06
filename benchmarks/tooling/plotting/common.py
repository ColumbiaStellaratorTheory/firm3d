"""Shared pieces of the benchmark plots: runs, machines, legend, and style.

Every kind of benchmark is plotted with the same encoding: colour is the
backend (CPU blue, GPU orange) and line style the machine, both spelled out
in a legend below the figure. Each machine is drawn from its runs that
passed the sanity check: its traces from the latest, each timing the median
over its runs (combined_run), and it keeps its line style for good: styles
go to machines in order of their first run. Runs of different workloads are
never mixed.
"""

import functools
import json
import statistics
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.typing import LineStyleType

from tooling import machine as mach
from tooling.common import CPU_REPEAT_MAX_PARTICLES, REPO_ROOT, TIMING_REPEATS

# dataviz reference palette (validated): slot 1 blue = CPU, slot 2 orange = GPU,
# slot 3 aqua = a reference run's trace (the first three validate all-pairs)
C_CPU = "#2a78d6"
C_GPU = "#eb6834"
C_REFERENCE = "#1baf7a"
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e5e4e0"

# One line style per machine, in order of the machines' first runs. A fifth
# machine is an error until a further encoding is chosen.
LINESTYLES: tuple[LineStyleType, ...] = ("-", "--", ":", "-.")
ALPHA = 0.7  # lets coincident curves from several machines show through
LINEWIDTH = 2.0
LEGEND_HEADER = Line2D([], [], linestyle="none")

# A timing is "busy" when other processes (its others_cores, tooling/
# machine.py Stopwatch) left its leg less than this share of the cores the
# leg uses: the CPU leg's ranks, the Metal leg's one host thread (the GPU's
# own contention is not measured). On a 10-core M4 running 10 ranks, more
# than one core's worth: at rest, with a browser and a terminal open, its
# other processes used 0.35-0.5 cores, and a macOS background service alone
# took a whole core for minutes at a time. One whose thermal state at its
# end was not nominal is "warm".
FREE_SHARE = 0.9
METAL_HOST_CORES = 1
# the timings of a timed entry (one holding a wall_s) that are combined
# across a machine's runs
TIMING_KEYS = ("wall_s", "field_build_s")
# what every page says of its timings, below its summary table, wrapped as
# the Markdown linter's line limit asks
TIMING_NOTE = textwrap.fill(
    "Timings are each machine's medians over its runs of this benchmark "
    f"(Runs), each of which times the GPU's ensembles {TIMING_REPEATS} times, "
    f"and the CPU's of up to {CPU_REPEAT_MAX_PARTICLES:,} particles. "
    "A timing taken while other processes left its leg less than "
    f"{FREE_SHARE:.0%} of the cores it uses (the CPU leg's ranks, one for "
    "the GPU leg's host thread), or while the Mac was warm, is left out of "
    "a median when the machine has a timing without either; "
    "† marks a median of such timings alone, drawn hollow in the plots, "
    "where bars span a timing's repeats and runs. "
    "Repeats of the same CPU work on an M4 MacBook Pro in use varied by up "
    "to 20% (2026-12-03), so smaller differences between two timings are "
    "within the noise.",
    width=88,
)


@dataclass(frozen=True)
class Run:
    """One filed benchmark run: its record and both legs' results."""

    folder: Path
    record: dict[str, Any]
    cpu: dict[str, Any]
    metal: dict[str, Any]

    @property
    def created(self) -> datetime:
        return datetime.fromisoformat(self.record["created"])

    @property
    def machine_key(self) -> tuple[str | int, ...]:
        """Contributor plus hardware: two people's identical Macs stay apart."""
        return (self.record["tag"], *mach.hardware_key(self.record["machine"]))


@dataclass(frozen=True)
class Series:
    """A machine as plotted: its runs combined (combined_run), the number of
    runs, legend label, and line style."""

    run: Run
    runs: int
    label: str
    linestyle: LineStyleType
    first_run: datetime  # of this machine, which fixes its line style


@dataclass(frozen=True)
class Headline:
    """One machine's row of one benchmark in the at-a-glance table."""

    first_run: datetime  # of the machine on this benchmark: orders its rows
    label: str  # the machine, as the run the numbers come from names it
    speedup: str  # the speedup cell, saying what was timed
    physics: str  # the physics cell, saying what was compared


@dataclass(frozen=True)
class Tables:
    """What one benchmark contributes to the documentation.

    ``page`` maps a marker name in <benchmark>.md to the Markdown table that
    belongs between its markers; ``headline`` holds, per machine (keyed by
    Run.machine_key), its row of the at-a-glance table in README.md, whose
    rows ``glance_title`` names.
    """

    page: dict[str, str]
    headline: dict[tuple[str | int, ...], Headline]
    glance_title: str


def headline(series: Series, speedup: str, physics: str) -> tuple[tuple, Headline]:
    """One machine's at-a-glance row, keyed for Tables.headline."""
    return series.run.machine_key, Headline(
        series.first_run, series.label, speedup, physics
    )


def load_runs(bench_dir: Path) -> list[Run]:
    """All completed runs of one benchmark, oldest first."""
    runs = []
    for folder in sorted(p for p in bench_dir.iterdir() if p.is_dir()):
        if folder.name.endswith(".incomplete") or not (folder / "run.json").exists():
            warn(f"skipping {folder.name}: run did not complete")
            continue
        runs.append(
            Run(
                folder,
                json.loads((folder / "run.json").read_text()),
                json.loads((folder / "cpu.json").read_text()),
                json.loads((folder / "metal.json").read_text()),
            )
        )
    return sorted(runs, key=lambda r: r.created)


def check_comparable(runs: list[Run]) -> None:
    """Refuse to mix workloads; warn when the Metal code differs.

    Raises
    ------
    ValueError
        If the runs' config or equilibrium fingerprints differ.
    """
    for key in ("config", "equilibrium"):
        prints = {r.record["fingerprints"][key] for r in runs}
        if len(prints) > 1:
            listing = "\n".join(
                f"  {r.folder.name}: {r.record['fingerprints'][key][:12]}" for r in runs
            )
            raise ValueError(
                f"runs in {runs[0].folder.parent.name} trace different workloads "
                f"({key} fingerprints differ); give the changed workload its own "
                f"benchmark name:\n{listing}"
            )


def select_series(runs: list[Run]) -> list[Series]:
    """Latest passing run per machine, with stable line styles and labels.

    Raises
    ------
    ValueError
        If there are more machines than line styles.
    """
    passing = []
    for run in runs:
        if run.record["sanity"]["passed"]:
            passing.append(run)
        else:
            warn(f"skipping {run.folder.name}: failed its sanity check")

    by_machine: dict[tuple[str | int, ...], list[Run]] = {}
    for run in passing:  # oldest first, so machines appear by first run
        by_machine.setdefault(run.machine_key, []).append(run)
    if len(by_machine) > len(LINESTYLES):
        raise ValueError(
            f"{len(by_machine)} machines but only {len(LINESTYLES)} line styles "
            f"({' '.join(map(str, LINESTYLES))}); "
            "choose a further encoding in tooling/plotting/common.py"
        )

    combined = [comparable_runs(machine_runs) for machine_runs in by_machine.values()]
    latest = [machine_runs[-1] for machine_runs in combined]
    firsts = [machine_runs[0].created for machine_runs in by_machine.values()]
    # identical hardware from two contributors is told apart by their tags
    hardware = [mach.hardware_key(r.record["machine"]) for r in latest]
    labels = [
        mach.label(r.record["machine"])
        + (f" [{r.record['tag']}]" if hardware.count(hw) > 1 else "")
        for r, hw in zip(latest, hardware, strict=True)
    ]
    if len({r.record["fingerprints"]["metal_sources"] for r in latest}) > 1:
        warn("the plotted runs used different Metal kernel sources")
    return [
        Series(combined_run(runs), len(runs), label, style, first)
        for runs, label, style, first in zip(
            combined, labels, LINESTYLES, firsts, strict=False
        )
    ]


def comparable_runs(runs: list[Run]) -> list[Run]:
    """A machine's runs (oldest first) whose timings combine with its
    latest's: the same number of CPU ranks, the same Metal sources, the same
    GPU host code (gpu_host_code) and the same macOS (each release brings a
    new Metal shader compiler), which the workload's fingerprint leaves free.
    The others are named in a warning."""
    latest = runs[-1]

    def setup(r: Run) -> tuple[Any, str, str | None, str]:
        return (
            r.record["mpi_ranks"],
            r.record["fingerprints"]["metal_sources"],
            gpu_host_code(r.record.get("software", {}).get("commit")),
            r.record["machine"]["macos"],
        )

    kept = [r for r in runs if setup(r) == setup(latest)]
    if left := [r.folder.name for r in runs if r not in kept]:
        warn(
            f"{len(left)} run(s) with other CPU ranks, Metal sources, GPU host "
            "code or macOS than the machine's latest left out of its timings: "
            f"{', '.join(left)}"
        )
    return kept


# the Python that drives the GPU: how it lays out, hands over and launches
# a trace moves GPU timings as much as the kernel does, without changing the
# Metal sources (until 33a354cd every Cartesian launch copied its table)
GPU_HOST_CODE = "src/firm3d/catapult"


@functools.cache
def gpu_host_code(commit: str | None, repo: Path = REPO_ROOT) -> str | None:
    """Git's tree id of GPU_HOST_CODE at a run's commit, or None when the run
    names no commit or this checkout lacks it (as a shallow clone does), in
    which case runs pool as before."""
    if commit is None:
        return None
    found = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{commit}:{GPU_HOST_CODE}"],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    return found.stdout.strip() if found.returncode == 0 else None


def combined_run(runs: list[Run]) -> Run:
    """A machine's runs (oldest first, comparable_runs) as one: the latest,
    with every timed entry's timings the medians over the runs.

    A timed entry is a dict holding a ``wall_s`` (a scaling ensemble, the
    validation ensemble, a conservation cell); runs of one workload hold the
    same entries in the same places. An entry timed several times in a run
    holds each timing under ``repeats`` (tooling.common.time_in_rounds), and
    each counts as a timing of its own. Each entry gains ``timings`` (the
    timings its medians are over), ``runs`` (the runs they come from),
    ``wall_s_range`` (their least and greatest wall times) and ``flagged``:
    the medians are over the clean timings (is_clean) when there are any,
    and over all, flagged, when none is.
    """
    latest = runs[-1]
    cores = int(latest.record["machine"]["cpu_cores"])
    cpu = (cores, int(latest.record["mpi_ranks"]))
    metal = (cores, METAL_HOST_CORES)
    return Run(
        latest.folder,
        latest.record,
        _combine([r.cpu for r in runs], cpu),
        _combine([r.metal for r in runs], metal),
    )


def _combine(nodes: list[Any], cores: tuple[int, int]) -> Any:
    """One node of the runs' results, combined (combined_run); cores is the
    Mac's and the leg's, for is_clean."""
    latest = nodes[-1]
    if isinstance(latest, dict):
        if "wall_s" in latest:
            return _combine_timed(nodes, cores)
        return {
            key: _combine([n[key] for n in nodes], cores)
            if isinstance(value, dict | list)
            else value
            for key, value in latest.items()
        }
    if isinstance(latest, list) and any(isinstance(x, dict) for x in latest):
        return [_combine([n[i] for n in nodes], cores) for i in range(len(latest))]
    return latest


def _combine_timed(
    entries: list[dict[str, Any]], cores: tuple[int, int]
) -> dict[str, Any]:
    """One timed entry of the runs, its timings the medians (combined_run)."""
    # (run, timing): a repeat carries its entry's untimed fields (field_build_s)
    timings = [
        (run, {**e, **t})
        for run, e in enumerate(entries)
        for t in e.get("repeats", [e])
    ]
    clean = [(run, t) for run, t in timings if is_clean(t, *cores)]
    used = clean or timings
    combined = {k: v for k, v in entries[-1].items() if k != "repeats"}
    for key in TIMING_KEYS:
        if key in combined:
            combined[key] = statistics.median(t[key] for _, t in used)
    walls = [t["wall_s"] for _, t in used]
    combined.update(
        timings=len(used),
        runs=len({run for run, _ in used}),
        wall_s_range=(min(walls), max(walls)),
        flagged=not clean,
    )
    return combined


def is_clean(entry: dict[str, Any], mac_cores: int, leg_cores: int) -> bool:
    """Whether a timing was taken with the Mac neither busy nor warm
    (FREE_SHARE), for a leg using leg_cores of the Mac's mac_cores; one
    filed without its conditions counts as clean."""
    free = mac_cores - entry.get("others_cores", 0.0)
    busy = free < FREE_SHARE * min(leg_cores, mac_cores)
    return not busy and entry.get("thermal_state", "nominal") == "nominal"


# what a headline speedup says when its CPU time is a single timing: the
# CPU's large ensembles are timed once per run (tooling.common.repeats)
ONE_CPU_TIMING = "1 CPU timing"


def timings(entry: dict[str, Any]) -> int:
    """How many timings a timed entry's wall time rests on: a combined
    entry's ``timings`` (combined_run), else its own repeats."""
    return entry.get("timings", len(entry.get("repeats", [entry])))


def timing_cell(entry: dict[str, Any], digits: int = 1) -> str:
    """A combined timed entry's wall time for a table, † when flagged."""
    return f"{entry['wall_s']:.{digits}f} s" + ("†" if entry.get("flagged") else "")


def add_legend(
    fig: Figure,
    series: list[Series],
    backends: bool = True,
    backend_markers: bool = False,
    extra_backends: tuple[tuple[Line2D, str], ...] = (),
) -> None:
    """Legend below the axes: backend colours, then machine line styles.

    Grouping the two encodings keeps the legend at (machines + 2) entries
    instead of one entry per machine and backend. ``extra_backends`` follow
    the CPU and GPU, for traces that are no machine's (a reference run).
    """
    entries: list[tuple[Line2D, str]] = []
    if backends:
        entries += [
            (LEGEND_HEADER, "Backend"),
            (
                Line2D(
                    [],
                    [],
                    color=C_CPU,
                    linewidth=LINEWIDTH,
                    marker="o" if backend_markers else "",
                ),
                "CPU, float64, MPI over particles",
            ),
            (
                Line2D(
                    [],
                    [],
                    color=C_GPU,
                    linewidth=LINEWIDTH,
                    marker="s" if backend_markers else "",
                ),
                "Metal GPU, float32",
            ),
            *extra_backends,
        ]
    entries.append((LEGEND_HEADER, "Machine"))
    entries += [
        (
            Line2D([], [], color=TEXT_2, linewidth=LINEWIDTH, linestyle=s.linestyle),
            s.label,
        )
        for s in series
    ]
    handles, labels = zip(*entries, strict=True)
    legend = fig.legend(
        handles,
        labels,
        loc="outside lower left",
        frameon=False,
        fontsize=9,
        handlelength=3.5,
        labelcolor=TEXT,
    )
    for text, handle in zip(legend.get_texts(), handles, strict=True):
        if handle is LEGEND_HEADER:
            text.set_fontweight("bold")


def style_axis(ax: Axes) -> None:
    """Recessive grid and spines, secondary ink for labels."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.grid(False, which="minor")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)


def warn(message: str) -> None:
    """Print a warning to stderr."""
    print(f"warning: {message}", file=sys.stderr)


def tol_text(tol: float) -> str:
    """A tolerance as plots and tables print it: 1e-7, not 1e-07."""
    return f"{tol:g}".replace("e-0", "e-")


def mark_timings(
    ax: Axes,
    x: np.ndarray,
    y: np.ndarray,
    entries: list[dict[str, Any]],
    marker: str,
    color: str,
    timing_axis: str = "y",
) -> None:
    """Over plotted points (x, y) whose ``timing_axis`` coordinate is the
    timing of combined entries (combined_run): each timing's range over its
    timings where it has several, and a hollow marker where it is a median
    of busy or warm timings alone (TIMING_NOTE)."""
    x, y = np.asarray(x), np.asarray(y)
    t = y if timing_axis == "y" else x
    ranged = np.array([e.get("timings", 1) > 1 for e in entries], dtype=bool)
    if ranged.any():
        lo = np.array([e["wall_s_range"][0] for e in entries])[ranged]
        hi = np.array([e["wall_s_range"][1] for e in entries])[ranged]
        span = np.array([t[ranged] - lo, hi - t[ranged]])
        xerr, yerr = (None, span) if timing_axis == "y" else (span, None)
        ax.errorbar(
            x[ranged],
            y[ranged],
            xerr=xerr,
            yerr=yerr,
            fmt="none",
            ecolor=color,
            elinewidth=1.0,
            capsize=3,
            alpha=ALPHA,
        )
    flagged = np.array([bool(e.get("flagged")) for e in entries], dtype=bool)
    if flagged.any():
        ax.plot(
            x[flagged],
            y[flagged],
            linestyle="none",
            marker=marker,
            markerfacecolor=SURFACE,
            markeredgecolor=color,
        )
