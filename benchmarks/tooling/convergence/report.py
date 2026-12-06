"""Tables and plots of the loss-convergence study's runs.

From benchmarks/:

Usage
-----
python -m tooling.convergence.report studies/loss-convergence/config.yaml OUT

reads every run under OUT (tooling/convergence/run.py), checks that each
case's runs traced the same markers, and writes OUT/summary.md (the tables),
OUT/summary.json, and OUT/plots/*.png. A run missing from OUT leaves its
rows and comparisons out.
"""

import json
import sys
import textwrap
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from tooling import common as bc
from tooling.analysis import physics_check as phys
from tooling.convergence import study as st
from tooling.plotting import common as pc

# field-error columns, as run.evaluate orders them
FIELD_COLUMNS = ("|B|", "d|B|/ds", "d|B|/dtheta", "d|B|/dzeta", "G", "iota")
GRADIENT_COLUMNS = slice(1, 4)
PLOT_DPI = 150
WIDE_FIGURE_IN = 9.0  # figures this wide [in] or wider: legends in two columns
LABEL_WIDTH = 34  # characters per line of a comparison's label in the plot


@dataclass(frozen=True)
class RunResult:
    """One filed run: its spec, losses, timing, and field error."""

    spec: st.RunSpec
    loss: st.LossFraction
    wall_s: float
    ensemble_sha256: str
    field_error: dict[str, Any] | None
    final_states: np.ndarray | None  # None when the per-marker file is not filed


def main(argv: list[str]) -> None:
    """Write the study's tables and plots (see the module docstring).

    Raises
    ------
    SystemExit
        On the wrong number of arguments.
    """
    if len(argv) != 2:
        sys.exit(__doc__)
    study = st.Study.from_config(bc.load_config(Path(argv[0])))
    out_dir = Path(argv[1])
    results = {name: load_case(out_dir, case) for name, case in study.cases.items()}
    checks = {
        name: st.compare_runs(
            filed_final_states(results[name]),
            case.comparisons,
            case.tmax_s,
        )
        for name, case in study.cases.items()
    }
    (out_dir / "summary.md").write_text(summary_markdown(study, results, checks))
    bc.write_json(out_dir / "summary.json", summary_json(results, checks))
    plots = out_dir / "plots"
    plots.mkdir(exist_ok=True)
    for name, fig in (
        ("loss_vs_resolution", plot_loss_vs_resolution(study, results)),
        ("comparisons", plot_comparisons(study, checks)),
        ("field_error", plot_field_error(study, results)),
    ):
        fig.savefig(plots / f"{name}.png", dpi=PLOT_DPI)


def load_case(out_dir: Path, case: st.Case) -> dict[str, RunResult]:
    """The case's runs filed under out_dir, in the config's order.

    A run whose per-marker file is missing (too large for the repository,
    say) keeps its losses, from its record, and drops out of the
    comparisons.

    Raises
    ------
    ValueError
        If the runs did not all trace the same markers, or a run's file
        disagrees with the config on its spec, markers or tracing time.
    """
    results: dict[str, RunResult] = {}
    for name, spec in case.runs.items():
        path = out_dir / case.name / f"{name}.json"
        if not path.exists():
            pc.warn(f"{case.name}/{name}: not run yet, left out")
            continue
        record = json.loads(path.read_text())
        if record["nparticles"] != case.nparticles or record["tmax_s"] != case.tmax_s:
            raise ValueError(f"{path}: traced another workload than the config's")
        if st.RunSpec.from_entry(name, filed_entry(record["spec"])) != spec:
            raise ValueError(f"{path}: its run spec differs from the config's")
        final_path = bc.final_states_path(path)
        final = None
        if final_path.exists():
            final = np.load(final_path)["final_states"]
            loss = st.loss_fraction(final, case.tmax_s)
        else:
            pc.warn(f"{case.name}/{name}: no per-marker file, left out of comparisons")
            n_lost = int(record["n_lost"])
            loss = st.LossFraction(
                n_lost,
                case.nparticles,
                *st.clopper_pearson(n_lost, case.nparticles, st.CONFIDENCE),
            )
        results[name] = RunResult(
            spec=spec,
            loss=loss,
            wall_s=float(record["trace"]["wall_s"]),
            ensemble_sha256=record["ensemble_sha256"],
            field_error=record.get("field_error"),
            final_states=final,
        )
    st.check_same_markers({k: r.ensemble_sha256 for k, r in results.items()})
    return results


def filed_final_states(runs: dict[str, RunResult]) -> dict[str, np.ndarray]:
    """Run name -> final states, of the runs whose per-marker file is filed."""
    return {k: r.final_states for k, r in runs.items() if r.final_states is not None}


def filed_entry(spec: dict[str, Any]) -> dict[str, Any]:
    """A run's filed spec as a config entry: the keys its backend takes."""
    drop = "table_from" if spec["backend"] == "cpu" else "ranks"
    return {k: v for k, v in spec.items() if k != drop}


def summary_markdown(
    study: st.Study,
    results: dict[str, dict[str, RunResult]],
    checks: dict[str, list[tuple[st.ComparisonSpec, phys.Comparison]]],
) -> str:
    """The study's tables, one section per case."""
    parts = [f"# Loss-convergence study: {study.description}", ""]
    for name, case in study.cases.items():
        parts += [
            f"## {name} ({case.nparticles:,} markers, {case.tmax_s:g} s)",
            "",
            runs_table(results[name]),
            "",
            comparisons_table(checks[name]),
            "",
        ]
        if any(r.field_error for r in results[name].values()):
            parts += [field_error_table(results[name]), ""]
    return "\n".join(parts)


def runs_table(results: dict[str, RunResult]) -> str:
    """Markdown table of each run's losses with their exact interval."""
    rows = [
        "| Run | Backend | Field | Cells | tol | Lost | Loss fraction (95% CI) "
        "| Trace |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, r in results.items():
        s = r.spec
        field = "CPU interpolant" if s.backend == "cpu" else table_text(s.table_from)
        if s.nudge_s_rel:
            field += f", starts nudged {s.nudge_s_rel:g}"
        rows.append(
            f"| {name} | {backend_text(s.backend)} | {field} | {s.resolution} | "
            f"{pc.tol_text(s.tol)} | {r.loss.n_lost} | {r.loss.fraction:.2%} "
            f"({r.loss.low:.2%} to {r.loss.high:.2%}) | {r.wall_s:.0f} s |"
        )
    return "\n".join(rows)


def comparisons_table(checks: list[tuple[st.ComparisonSpec, phys.Comparison]]) -> str:
    """Markdown table of each comparison's marker-by-marker check."""
    rows = [
        "| Isolates | a → b | Fates differ (a only / b only) | McNemar p | "
        "Losses, b vs a (95% CI) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for spec, c in checks:
        if c.identical:
            cells = ["identical", "", ""]
        else:
            lo, hi = c.loss_change_ci
            cells = [
                f"{c.only_a + c.only_b} ({c.only_a} / {c.only_b})",
                f"{c.fate_p:.2g}",
                f"{c.loss_change:+.1%} ({lo:+.1%} to {hi:+.1%})",
            ]
        rows.append(f"| {spec.isolates} | {spec.a} → {spec.b} | {' | '.join(cells)} |")
    return "\n".join(rows)


def field_error_table(results: dict[str, RunResult]) -> str:
    """Markdown table of each GPU table's scaled field error: of B = |B|,
    and of its gradient ∇B, the worst of its three components."""
    rows = [
        "| Run | Cells | Against | B: max | B: rms | ∇B: max | ∇B: rms |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, r in results.items():
        if r.field_error is None:
            continue
        for against, err in r.field_error.items():
            grad_max = max(err["max"][GRADIENT_COLUMNS])
            grad_rms = max(err["rms"][GRADIENT_COLUMNS])
            rows.append(
                f"| {name} | {r.spec.resolution} | {against_text(against)} | "
                f"{err['max'][0]:.1e} | {err['rms'][0]:.1e} | {grad_max:.1e} | "
                f"{grad_rms:.1e} |"
            )
    return "\n".join(rows)


def summary_json(
    results: dict[str, dict[str, RunResult]],
    checks: dict[str, list[tuple[st.ComparisonSpec, phys.Comparison]]],
) -> dict[str, Any]:
    """The tables' numbers, machine-readable."""
    return {
        case: {
            "runs": {
                k: {
                    "n_lost": r.loss.n_lost,
                    "nparticles": r.loss.nparticles,
                    "loss_fraction_ci": [r.loss.low, r.loss.high],
                    "wall_s": r.wall_s,
                    "field_error": r.field_error,
                }
                for k, r in runs.items()
            },
            "comparisons": [{**asdict(s), **asdict(c)} for s, c in checks[case]],
        }
        for case, runs in results.items()
    }


def backend_text(backend: str) -> str:
    return "CPU float64" if backend == "cpu" else "Metal float32"


def table_text(table_from: str) -> str:
    return (
        "table of exact field"
        if table_from == "radial_interpolant"
        else "table of CPU interpolant"
    )


def against_text(against: str) -> str:
    return {
        "vs_radial_interpolant": "exact field",
        "vs_cpu_interpolant": "CPU interpolant, same cells",
    }[against]


def is_scan(spec: st.RunSpec, scan_tol: float) -> bool:
    """Whether a run belongs to its backend's resolution scan: the runs at
    the case's scan tolerance, of the exact field's table (a GPU run's), on
    markers not nudged."""
    return (
        spec.tol == scan_tol
        and spec.nudge_s_rel == 0.0
        and spec.table_from == "radial_interpolant"
    )


def plot_loss_vs_resolution(
    study: st.Study, results: dict[str, dict[str, RunResult]]
) -> Figure:
    """Loss fraction against field resolution, one panel per case, each
    run with its exact 95% interval; runs off the scans as open markers."""
    fig = Figure(figsize=(5.0 * len(study.cases), 5.0), layout="constrained")
    axes = fig.subplots(1, len(study.cases), squeeze=False)[0]
    for ax, (name, runs) in zip(axes, results.items(), strict=True):
        pc.style_axis(ax)
        scan_tol = study.cases[name].scan_tol
        for backend, color in (("cpu", pc.C_CPU), ("metal", pc.C_GPU)):
            scan = sorted(
                (
                    r
                    for r in runs.values()
                    if r.spec.backend == backend and is_scan(r.spec, scan_tol)
                ),
                key=lambda r: r.spec.resolution,
            )
            draw_losses(ax, scan, color, "o" if backend == "cpu" else "s", True)
            others = [
                r
                for r in runs.values()
                if r.spec.backend == backend and not is_scan(r.spec, scan_tol)
            ]
            for r in others:
                draw_losses(ax, [r], color, off_scan_marker(r.spec), False)
        ax.set_xscale("log", base=2)
        resolutions = sorted({r.spec.resolution for r in runs.values()})
        ax.set_xticks(resolutions, [str(n) for n in resolutions])
        ax.minorticks_off()
        ax.set_xlabel("field cells per dimension", color=pc.TEXT_2)
        ax.set_ylabel("markers lost by tmax (%)", color=pc.TEXT_2)
        ax.set_title(f"{name}, tol {pc.tol_text(scan_tol)}", color=pc.TEXT, fontsize=11)
    legend_below(fig, loss_legend())
    return fig


def draw_losses(
    ax: Any, runs: list[RunResult], color: str, marker: str, scan: bool
) -> None:
    """Runs' loss fractions [%] with their intervals, joined when a scan."""
    if not runs:
        return
    x = np.array([r.spec.resolution * x_offset(r.spec, scan) for r in runs])
    y = np.array([100 * r.loss.fraction for r in runs])
    err = np.array(
        [[y_ - 100 * r.loss.low, 100 * r.loss.high - y_] for r, y_ in zip(runs, y)]
    ).T
    ax.errorbar(
        x,
        y,
        yerr=err,
        color=color,
        marker=marker,
        markerfacecolor=color if scan else "none",
        linestyle="-" if scan else "none",
        linewidth=pc.LINEWIDTH,
        alpha=pc.ALPHA,
        capsize=3,
    )


# relative shifts on the resolution axis, so that runs at one resolution
# stand side by side: the CPU's left of the GPU's, off-scan runs outside
X_OFFSETS = {"cpu": 0.96, "tol": 1.05, "table": 1.10, "nudge": 1.15}


def x_offset(spec: st.RunSpec, scan: bool) -> float:
    """Where a run is drawn on the resolution axis, relative to its own."""
    if scan:
        return X_OFFSETS["cpu"] if spec.backend == "cpu" else 1.0
    kind = off_scan_kind(spec)
    if spec.backend == "cpu":
        return X_OFFSETS["cpu"] / X_OFFSETS[kind]
    return X_OFFSETS[kind]


def off_scan_kind(spec: st.RunSpec) -> str:
    """What sets a run apart from its backend's scan: a nudge, a table of
    the CPU's interpolant, or else its tolerance."""
    if spec.nudge_s_rel:
        return "nudge"
    if spec.table_from != "radial_interpolant" and spec.backend == "metal":
        return "table"
    return "tol"


def off_scan_marker(spec: st.RunSpec) -> str:
    """The marker of a run off its backend's scan."""
    return {"nudge": "v", "table": "D", "tol": "^"}[off_scan_kind(spec)]


def loss_legend() -> list[tuple[Line2D, str]]:
    """Legend entries of the loss plot."""

    def entry(color: str, marker: str, filled: bool = True) -> Line2D:
        return Line2D(
            [],
            [],
            color=color,
            marker=marker,
            markerfacecolor=color if filled else "none",
            linestyle="-" if filled else "none",
        )

    return [
        (entry(pc.C_CPU, "o"), "CPU float64, its interpolant"),
        (entry(pc.C_GPU, "s"), "Metal float32, table of the exact field"),
        (entry(pc.TEXT_2, "^", False), "tighter tolerance"),
        (entry(pc.C_GPU, "D", False), "Metal, table of the CPU's interpolant (suite)"),
        (entry(pc.C_GPU, "v", False), "Metal, starts nudged by float32 roundoff"),
    ]


def plot_comparisons(
    study: st.Study,
    checks: dict[str, list[tuple[st.ComparisonSpec, phys.Comparison]]],
) -> Figure:
    """Each comparison's change in markers lost with its 95% interval, one
    panel per case, the floor comparison's interval shaded behind."""
    rows = max(len(c) for c in checks.values())
    fig = Figure(
        figsize=(6.0 * len(study.cases), 1.0 + 0.55 * rows), layout="constrained"
    )
    axes = fig.subplots(1, len(study.cases), squeeze=False)[0]
    for ax, (name, pairs) in zip(axes, checks.items(), strict=True):
        pc.style_axis(ax)
        runs = study.cases[name].runs
        for i, (spec, c) in enumerate(pairs):
            lo, hi = c.loss_change_ci
            if is_floor(runs[spec.a], runs[spec.b]):
                ax.axvspan(100 * lo, 100 * hi, color=pc.GRID, alpha=pc.ALPHA, zorder=0)
            metal = "metal" in (runs[spec.a].backend, runs[spec.b].backend)
            ax.errorbar(
                100 * c.loss_change,
                i,
                xerr=[[100 * (c.loss_change - lo)], [100 * (hi - c.loss_change)]],
                color=pc.C_GPU if metal else pc.C_CPU,
                marker="o",
                capsize=3,
                alpha=pc.ALPHA,
            )
            ax.annotate(
                f"{c.only_a + c.only_b} differ",
                (100 * hi, i),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=pc.TEXT_2,
            )
        ax.axvline(0.0, color=pc.TEXT_2, linewidth=0.8)
        ax.set_yticks(
            range(len(pairs)),
            [textwrap.fill(s.isolates, LABEL_WIDTH) for s, _ in pairs],
            fontsize=8,
        )
        ax.invert_yaxis()
        ax.set_xlabel("change in markers lost, b vs a (%), 95% CI", color=pc.TEXT_2)
        ax.set_title(name, color=pc.TEXT, fontsize=11)
    legend_below(
        fig,
        [
            (Line2D([], [], color=pc.C_GPU, marker="o"), "a Metal run compared"),
            (Line2D([], [], color=pc.C_CPU, marker="o"), "two CPU runs compared"),
            (
                Line2D([], [], color=pc.GRID, linewidth=8),
                "floor: starts nudged by float32 roundoff",
            ),
        ],
    )
    return fig


def is_floor(a: st.RunSpec, b: st.RunSpec) -> bool:
    """Whether two runs differ only in a nudge of their markers: the floor."""
    return a.nudge_s_rel != b.nudge_s_rel and replace(
        a, name="", nudge_s_rel=0.0
    ) == replace(b, name="", nudge_s_rel=0.0)


def plot_field_error(
    study: st.Study, results: dict[str, dict[str, RunResult]]
) -> Figure:
    """Each GPU table's largest scaled error against the exact field, |B|
    and its gradient, against resolution; one line per benchmark (cases of
    one benchmark share its field, and the first case with a scan draws it)."""
    fig = Figure(figsize=(6.0, 4.5), layout="constrained")
    ax = fig.subplots()
    pc.style_axis(ax)
    entries = []
    drawn: set[str] = set()
    resolutions: set[int] = set()
    for name, runs in results.items():
        benchmark = study.cases[name].benchmark
        scan_tol = study.cases[name].scan_tol
        scan = sorted(
            (
                r
                for r in runs.values()
                if r.spec.backend == "metal" and is_scan(r.spec, scan_tol)
            ),
            key=lambda r: r.spec.resolution,
        )
        if not scan or benchmark in drawn:
            continue
        linestyle = pc.LINESTYLES[len(drawn) % len(pc.LINESTYLES)]
        drawn.add(benchmark)
        x = [r.spec.resolution for r in scan]
        resolutions.update(x)
        errs = [r.field_error["vs_radial_interpolant"] for r in scan if r.field_error]
        for values, color in (
            ([e["max"][0] for e in errs], pc.C_GPU),
            ([max(e["max"][GRADIENT_COLUMNS]) for e in errs], pc.C_REFERENCE),
        ):
            ax.plot(
                x, values, color=color, linestyle=linestyle, marker="s", alpha=pc.ALPHA
            )
        entries.append(
            (Line2D([], [], color=pc.TEXT_2, linestyle=linestyle), benchmark)
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(resolutions), [str(n) for n in sorted(resolutions)])
    ax.minorticks_off()
    ax.set_yscale("log")
    ax.set_xlabel("GPU table cells per dimension", color=pc.TEXT_2)
    ax.set_ylabel("largest error / largest value", color=pc.TEXT_2)
    legend_below(
        fig,
        [
            (Line2D([], [], color=pc.C_GPU, marker="s"), "|B|"),
            (
                Line2D([], [], color=pc.C_REFERENCE, marker="s"),
                "∇|B| (worst component)",
            ),
            *entries,
        ],
    )
    return fig


def legend_below(fig: Figure, entries: list[tuple[Line2D, str]]) -> None:
    """The figure's legend, below its axes."""
    handles, labels = zip(*entries, strict=True)
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        frameon=False,
        fontsize=9,
        ncols=2 if fig.get_figwidth() >= WIDE_FIGURE_IN else 1,
        labelcolor=pc.TEXT,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
