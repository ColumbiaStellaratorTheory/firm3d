"""Tables and plots of the outside-code study. From benchmarks/:

Usage
-----
python -m tooling.outside.report studies/outside-code/config.yaml OUT

Reads the markers and every filed run in OUT (runs not filed yet are
skipped and listed), and FIRM3D's filed traces the config names; writes
OUT/summary.md, OUT/summary.json and OUT/plots/.
"""

import itertools
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from tooling import common as bc
from tooling.outside import ascot, ascot_run
from tooling.outside import compare as cmp
from tooling.outside import run as runner
from tooling.outside import simple
from tooling.outside import study as st
from tooling.plotting import common as pc

PLOT_DPI = 150
FIGURE_SIZE_IN = (7.0, 4.6)
CURVE_POINTS = 400  # times of the loss-fraction curve, log-spaced
CURVE_TMIN_S = 1.0e-6  # start of the loss-fraction curve [s]
# |B| from J_perp = (1 - lambda^2) / B loses precision as lambda^2 -> 1
FIELD_CHECK_MAX_PITCH = 0.99
# bands of starting s the field check reports apart: the axis region, where
# the codes' near-axis continuations differ, and the rest
FIELD_CHECK_BANDS = (0.0, 0.01, 0.05, 1.0)
C_SIMPLE = pc.C_REFERENCE
C_SIMPLE_RK = "#8a5cd0"  # validated with the three above (CVD dE >= 9)
NO_VALUE = "–"  # an empty table cell fails markdownlint's table style (MD060)
PILOT_SUFFIX = "-pilot"  # a run of the first 100 markers, sizing the full one
COLOURS = {"firm3d-cpu": pc.C_CPU, "firm3d-gpu": pc.C_GPU, "rk45": C_SIMPLE_RK}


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
    sections, summary = [f"# Outside-code study\n\n{study.description}\n"], {}
    plots = out_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    for case in study.cases.values():
        data = load_case(out_dir, case)
        text, record = case_report(case, data)
        sections.append(text)
        summary[case.name] = record
        for name, fig in figures(case, data).items():
            fig.savefig(plots / f"{case.name}_{name}.png", dpi=PLOT_DPI)
            plt.close(fig)
    (out_dir / "summary.md").write_text("\n".join(sections).rstrip("\n") + "\n")
    bc.write_json(out_dir / "summary.json", summary)


@dataclass(frozen=True)
class CaseData:
    """A case's markers, traces, and the outside codes' field at the starts."""

    markers: dict[str, np.ndarray]  # the filed markers.npz, by array
    traces: dict[str, cmp.Trace]  # FIRM3D's, SIMPLE's and ASCOT5's, by label
    b_outside: dict[str, np.ndarray]  # run -> (n,) |B| [T] the code had at each start
    s_outside: dict[str, np.ndarray]  # ASCOT5 run -> (n,) its rho^2 at each start
    records: dict[str, dict[str, Any]]  # run -> its filed record
    missing: list[str]  # outside runs not filed yet


def load_case(out_dir: Path, case: st.Case) -> CaseData:
    """A case's filed markers, FIRM3D's traces, and the outside runs filed."""
    with np.load(out_dir / case.name / runner.MARKERS) as f:
        markers = {k: f[k] for k in f.files}
    traces = {}
    for label, path in case.firm3d.items():
        with np.load(path) as f:
            final = f["final_states"][: case.nparticles]
        traces[label] = cmp.Trace(label, final, np.ones(len(final), dtype=bool))
    speed = case.benchmark_config().particle.velocity
    b_outside, records, missing = {}, {}, []
    for run in case.simple_runs.values():
        path = runner.simple_result_path(out_dir, case.name, run.name)
        if not path.exists():
            missing.append(run.name)
            continue
        records[run.name] = bc.load_config(path)  # JSON is YAML
        with np.load(path.with_suffix(".npz")) as f:
            result = simple.SimpleResult(**{k: f[k] for k in f.files})
        traces[run.name] = cmp.Trace(
            run.name,
            result.final_states(speed, run.tmax_s, run.chartmap is not None),
            result.resolved(),
        )
        pitch = markers["vpar"][: run.nparticles] / speed
        b = result.b_start_tesla(pitch)
        b_outside[run.name] = np.where(
            np.abs(pitch) <= FIELD_CHECK_MAX_PITCH, b, np.nan
        )
    s_outside = {}
    for name in [] if case.ascot is None else case.ascot.runs:
        path = ascot_run.result_path(out_dir, case.name, name)
        if not path.exists():
            missing.append(name)
            continue
        records[name] = bc.load_config(path)
        with np.load(path.with_suffix(".npz")) as f:
            arrays = {k: f[k] for k in f.files}
        end = ascot.AscotEnd(
            arrays["endcond"], arrays["mileage"], arrays["rho"], arrays["errormsg"]
        )
        traces[name] = cmp.Trace(name, end.final_states(case.tmax_s), end.resolved())
        b_outside[name] = arrays["bnorm_start"]
        s_outside[name] = arrays["rho_start"] ** 2
    return CaseData(markers, traces, b_outside, s_outside, records, missing)


def case_report(case: st.Case, data: CaseData) -> tuple[str, dict[str, Any]]:
    """The case's markdown section and its summary record."""
    s0 = data.markers["points"][:, 0]
    summaries = [cmp.summarise(t, s0, case.tmax_s) for t in data.traces.values()]
    pairs = [
        cmp.compare_pair(data.traces[c.a], data.traces[c.b], case.tmax_s, case.prompt_s)
        for c in case.comparisons
        if c.a in data.traces and c.b in data.traces
    ]
    fields = {
        run: field_bands(b, s0, data.markers) for run, b in data.b_outside.items()
    }
    flux = {run: flux_check(s, s0) for run, s in data.s_outside.items()}
    text = "\n".join(
        part
        for part in [
            f"## Case {case.name}\n",
            f"{case.benchmark}'s first {case.nparticles} markers, "
            f"{case.tmax_s:g} s; prompt losses: before {case.prompt_s:g} s.\n",
            traces_table(summaries, data.records),
            pairs_table(pairs),
            prompt_tables(pairs, s0),
            fields_table(fields),
            flux_table(flux),
            f"Not filed yet: {', '.join(data.missing)}.\n" if data.missing else "",
        ]
        if part  # an empty part would leave a run of blank lines (MD012)
    )
    record = {
        "traces": [vars(s) for s in summaries],
        "comparisons": [pair_record(p) for p in pairs],
        "field_check": fields,
        "flux_check": flux,
        "missing": data.missing,
    }
    return text, record


def traces_table(summaries: list[cmp.TraceSummary], records: dict[str, Any]) -> str:
    """Markdown table of each trace's losses."""
    rows = [
        "| Trace | Markers | Unresolved | Lost | 95% interval | Lost from s < "
        f"{cmp.AXIS_S:g} | Smallest start s lost | Wall time |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in summaries:
        wall = records.get(s.label, {}).get("time", {}).get("wall_s")
        rows.append(
            f"| {s.label} | {s.n} | {s.n_unresolved} | {s.n_lost} "
            f"({100 * s.n_lost / max(s.n - s.n_unresolved, 1):.2f}%) | "
            f"{100 * s.low:.2f}–{100 * s.high:.2f}% | "
            f"{s.n_lost_near_axis} of {s.n_near_axis} | "
            f"{s.min_start_s_lost:.3g} | "
            f"{NO_VALUE if wall is None else f'{wall:.0f} s'} |"
        )
    return "\n".join(rows) + "\n"


def pairs_table(pairs: list[cmp.PairResult]) -> str:
    """Markdown table of the comparisons."""
    rows = [
        "| b against a | Markers | Excluded | Lost a / b | Only a / only b | "
        "Change in lost (95%) | McNemar p | KS D (p) | Prompt lost in both |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for p in pairs:
        c = p.check
        low, high = c.loss_change_ci
        rows.append(
            f"| {p.b} vs {p.a} | {p.n} | {p.n_excluded} | "
            f"{c.only_a + c.n_both} / {c.only_b + c.n_both} | "
            f"{c.only_a} / {c.only_b} | "
            f"{100 * c.loss_change:+.0f}% ({100 * low:+.0f}% to {100 * high:+.0f}%) | "
            f"{c.fate_p:.2g} | {p.ks_statistic:.2f} ({p.ks_p:.2g}) | "
            f"{p.prompt_agree} of {len(p.prompt)} |"
        )
    return "\n".join(rows) + "\n"


def prompt_tables(pairs: list[cmp.PairResult], s0: np.ndarray) -> str:
    """Per comparison, the markers lost promptly in either trace."""
    out = []
    for p in pairs:
        if not p.prompt:
            continue
        out += [
            f"Prompt losses, {p.b} vs {p.a} (marker: start s; loss times "
            "[ms], survivors at tmax):\n",
            "| Marker | Start s | t a | t b |",
            "| --- | --- | --- | --- |",
        ]
        out += [
            f"| {i} | {s0[i]:.4f} | {1e3 * ta:.4g} | {1e3 * tb:.4g} |"
            for i, ta, tb in p.prompt
        ]
        out.append("")
    return "\n".join(out)


def field_bands(
    b: np.ndarray, s0: np.ndarray, markers: dict[str, np.ndarray]
) -> dict[str, dict[str, dict[str, float]]]:
    """SIMPLE's |B| at the starts against FIRM3D's, per band of starting s.

    The two codes continue the m >= 1 harmonics to the axis differently,
    so the near-axis bands are reported apart from the rest. Bands with no
    usable start are left out.
    """
    n = len(b)
    out = {}
    for low, high in itertools.pairwise(FIELD_CHECK_BANDS):
        band = (s0[:n] >= low) & (s0[:n] < high) & np.isfinite(b)
        if not band.any():
            continue
        out[f"{low:g}-{high:g}"] = {
            "vs_radial_interpolant": cmp.field_check(
                b[band], markers["modB_exact"][:n][band]
            ),
            "vs_traced_interpolant": cmp.field_check(
                b[band], markers["modB_interp"][:n][band]
            ),
        }
    return out


def flux_check(s_outside: np.ndarray, s0: np.ndarray) -> dict[str, float]:
    """An outside code's flux label at the starts against FIRM3D's s."""
    n = len(s_outside)
    ok = np.isfinite(s_outside)
    diff = s_outside[ok] - s0[:n][ok]
    return {
        "npoints": int(ok.sum()),
        "n_nan": int((~ok).sum()),
        "max_abs_ds": float(np.max(np.abs(diff))) if diff.size else float("nan"),
        "rms_ds": float(np.sqrt(np.mean(diff**2))) if diff.size else float("nan"),
    }


def flux_table(flux: dict[str, dict[str, float]]) -> str:
    """Markdown table of ASCOT5's rho^2 at the starts against FIRM3D's s."""
    if not flux:
        return ""
    rows = [
        "rho^2 at the starts, ASCOT5 against FIRM3D's s:\n",
        "| ASCOT5 run | Points | Not evaluated | Largest difference | rms |",
        "| --- | --- | --- | --- | --- |",
    ]
    rows += [
        f"| {run} | {f['npoints']} | {f['n_nan']} | {f['max_abs_ds']:.2e} "
        f"| {f['rms_ds']:.2e} |"
        for run, f in flux.items()
    ]
    return "\n".join(rows) + "\n"


def fields_table(fields: dict[str, dict[str, dict[str, dict[str, float]]]]) -> str:
    """Markdown table of SIMPLE's |B| at the starts against FIRM3D's."""
    rows = [
        f"|B| at the starts (SIMPLE's at |lambda| <= {FIELD_CHECK_MAX_PITCH}) against "
        "FIRM3D's radial interpolant / its traced 48^3 interpolant:\n",
        "| Run | Start s | Points | Largest relative difference | rms |",
        "| --- | --- | --- | --- | --- |",
    ]
    for run, bands in fields.items():
        for band, f in bands.items():
            a, b = f["vs_radial_interpolant"], f["vs_traced_interpolant"]
            rows.append(
                f"| {run} | {band} | {a['npoints']} | "
                f"{a['max_abs_rel']:.2e} / {b['max_abs_rel']:.2e} "
                f"| {a['rms_rel']:.2e} / {b['rms_rel']:.2e} |"
            )
    return "\n".join(rows) + "\n"


def pair_record(p: cmp.PairResult) -> dict[str, Any]:
    """A comparison as JSON."""
    return {
        "a": p.a,
        "b": p.b,
        "n": p.n,
        "n_excluded": p.n_excluded,
        "check": vars(p.check),
        "ks_statistic": p.ks_statistic,
        "ks_p": p.ks_p,
        "prompt": p.prompt,
        "prompt_agree": p.prompt_agree,
    }


def figures(case: st.Case, data: CaseData) -> dict[str, Figure]:
    """The case's figures, by file stem."""
    return {
        "loss_fraction": plot_loss_fraction(case, data),
        "loss_times": plot_loss_times(case, data),
        "start_s": plot_start_s(case, data),
    }


def plotted(traces: dict[str, cmp.Trace]) -> dict[str, cmp.Trace]:
    """The traces the figures draw: not the pilots, whose 100 markers give
    bands wide enough to hide the rest (the tables list them)."""
    return {k: v for k, v in traces.items() if not k.endswith(PILOT_SUFFIX)}


def colour(label: str) -> str:
    """A trace's colour: FIRM3D's legs as the suite draws them, SIMPLE's
    integrators in their own; a pilot as its full run."""
    return COLOURS.get(label.removesuffix("-pilot"), C_SIMPLE)


def line_style(label: str) -> str:
    """Dashed for a pilot run."""
    return "--" if label.endswith("-pilot") else "-"


def plot_loss_fraction(case: st.Case, data: CaseData) -> Figure:
    """Loss fraction against time, each trace with its exact 95% band."""
    fig, ax = plt.subplots(figsize=FIGURE_SIZE_IN, layout="constrained")
    times = np.geomspace(CURVE_TMIN_S, case.tmax_s, CURVE_POINTS)
    entries = []
    for label, trace in plotted(data.traces).items():
        frac, low, high = cmp.loss_curve(trace, times, case.tmax_s)
        kw = {"color": colour(label), "alpha": pc.ALPHA}
        ax.step(
            times, 100 * frac, where="post", lw=pc.LINEWIDTH, ls=line_style(label), **kw
        )
        ax.fill_between(
            times,
            100 * low,
            100 * high,
            step="post",
            lw=0,
            alpha=0.12,
            color=kw["color"],
        )
        entries.append(
            (
                Line2D([], [], ls=line_style(label), lw=pc.LINEWIDTH, **kw),
                f"{label} ({trace.n})",
            )
        )
    ax.set_xscale("log")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("markers lost [%]")
    ax.set_title(f"{case.benchmark}: loss fraction, 95% exact bands", fontsize=10)
    pc.style_axis(ax)
    legend_below(fig, entries)
    return fig


def plot_loss_times(case: st.Case, data: CaseData) -> Figure:
    """Cumulative distribution of the loss times of each trace's lost markers."""
    fig, ax = plt.subplots(figsize=FIGURE_SIZE_IN, layout="constrained")
    entries = []
    for label, trace in plotted(data.traces).items():
        t = np.sort(trace.final[trace.lost(case.tmax_s), 0])
        if not t.size:
            continue
        kw = {
            "color": colour(label),
            "alpha": pc.ALPHA,
            "lw": pc.LINEWIDTH,
            "ls": line_style(label),
        }
        ax.step(t, np.arange(1, t.size + 1) / t.size, where="post", **kw)
        entries.append((Line2D([], [], **kw), f"{label} ({t.size} lost)"))
    ax.set_xscale("log")
    ax.set_xlabel("loss time [s]")
    ax.set_ylabel("cumulative share of the lost markers")
    ax.set_title(f"{case.benchmark}: loss times", fontsize=10)
    pc.style_axis(ax)
    legend_below(fig, entries)
    return fig


def plot_start_s(case: st.Case, data: CaseData) -> Figure:
    """Starting s of each trace's lost markers, against all markers'."""
    fig, ax = plt.subplots(figsize=FIGURE_SIZE_IN, layout="constrained")
    s0 = data.markers["points"][:, 0]
    entries = []
    all_kw = {"color": pc.TEXT, "alpha": 0.5, "lw": 1.0, "ls": ":"}
    ax.step(np.sort(s0), np.arange(1, s0.size + 1) / s0.size, where="post", **all_kw)
    entries.append((Line2D([], [], **all_kw), f"all {s0.size} markers"))
    for label, trace in plotted(data.traces).items():
        s = np.sort(s0[: trace.n][trace.lost(case.tmax_s)])
        if not s.size:
            continue
        kw = {
            "color": colour(label),
            "alpha": pc.ALPHA,
            "lw": pc.LINEWIDTH,
            "ls": line_style(label),
        }
        ax.step(s, np.arange(1, s.size + 1) / s.size, where="post", **kw)
        entries.append((Line2D([], [], **kw), f"{label}: {s.size} lost"))
    ax.axvline(cmp.AXIS_S, color=pc.GRID, lw=1.0)
    ax.set_xscale("log")
    ax.set_xlabel("starting s")
    ax.set_ylabel("cumulative share")
    ax.set_title(f"{case.benchmark}: where the lost markers started", fontsize=10)
    pc.style_axis(ax)
    legend_below(fig, entries)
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
        ncols=2,
        labelcolor=pc.TEXT,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
