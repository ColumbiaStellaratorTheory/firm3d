"""Runs of other codes that benchmarks are compared with.

Loss benchmarks are compared particle by particle, collisional ones in
distribution (tooling/analysis/collision_stats.py).

Each file in references/ describes one reference run, named by the file: where
its data lie, and which of its files holds the traces of which benchmark's
workload. A reference file is a
CSV with one row per particle, in the benchmark's sampling order: start state
(``s_start, t_start, z_start, vpar_start``) and, per trace, the time the trace
ended and its end state (``last_time_dbl, s_end_dbl, ...``, ``..._flt``). A
collisional example's file holds a single trace, its columns unsuffixed
(``last_time, s_end, ...``), plus the speed at the end (``v_end``):
upstream traces collisions on the GPU in double precision only. A
benchmark's validation ensemble of n particles is the first n rows: the
benchmark samples with the reference run's seed, so its particles are the
reference's (tests/benchmarks/test_reference_data.py checks this wherever the
data are present).

The data are not in the repository, so a reference may be unavailable on a
machine; ``load_traces`` then returns None, and make_plots leaves the page's
comparison as last written.
"""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from textwrap import wrap
from typing import Any

import numpy as np

from tooling import common as bc
from tooling.common import BENCH_DIR
from tooling.analysis import physics_check as phys

REFERENCES_DIR = BENCH_DIR / "references"
REFERENCE_KEYS = {"label", "description", "data_dir", "particle_data"}
# trace name -> suffix of its CSV columns
TRACES = {"double": "dbl", "single": "flt"}
# CSV columns of a trace's end, in the order of the benchmarks' final states
# (t, s, theta, zeta, vpar)
END_COLUMNS = ("last_time", "s_end", "t_end", "z_end", "vpar_end")
START_COLUMNS = ("s_start", "t_start", "z_start", "vpar_start")
# the speed at the end of a collisional trace, which collisions change
SPEED_COLUMN = "v_end"
# a collisional example's file in Cartesian coordinates: the start and the
# end in (x, y, z) [m], its final states (t, x, y, z, vpar)
CARTESIAN_END_COLUMNS = ("last_time", "x_end", "y_end", "z_end", "vpar_end")
CARTESIAN_START_COLUMNS = ("x_start", "y_start", "z_start", "vpar_start")
# the precision of a file's single unsuffixed trace (collisional examples)
UNSUFFIXED_TRACE = "double"
PROSE_WIDTH = (
    76  # characters per line of the notes below the table, as the pages' prose
)


@dataclass(frozen=True)
class Reference:
    """One reference run, as its file in references/ describes it."""

    name: str
    label: str  # what the pages call the code, e.g. "CUDA"
    description: str
    data_dir: Path
    particle_data: dict[str, str]  # benchmark -> CSV file name in data_dir

    @classmethod
    def from_entry(cls, name: str, entry: dict[str, Any]) -> "Reference":
        """Build from a reference file's content; a missing or unknown key raises.

        Raises
        ------
        ValueError
            If the entry's keys are not exactly REFERENCE_KEYS.
        """
        keys = set(entry)
        if keys != REFERENCE_KEYS:
            missing, unknown = REFERENCE_KEYS - keys, keys - REFERENCE_KEYS
            raise ValueError(
                f"reference {name!r}: missing {sorted(missing)}, "
                f"unknown {sorted(unknown)}"
            )
        return cls(
            name=name,
            label=str(entry["label"]),
            description=" ".join(str(entry["description"]).split()),
            data_dir=Path(entry["data_dir"]).expanduser(),
            particle_data={str(k): str(v) for k, v in entry["particle_data"].items()},
        )


@dataclass(frozen=True)
class ReferenceTraces:
    """A reference run's first n particles of one benchmark."""

    path: Path  # the CSV they were read from
    sha256: str  # of that CSV, so that a page records exactly which data it used
    # (n, 4) s, theta, zeta, vpar at the start; x, y, z, vpar in Cartesian
    starts: np.ndarray
    traces: dict[str, np.ndarray]  # TRACES name -> (n, 5) final states
    # (n,) speed at the end [m/s], for a collisional file's single trace
    speeds: np.ndarray | None = None
    coordinates: str = "boozer"  # or "cartesian": positions in (x, y, z)

    def collisional_final_states(
        self, flux_label: Callable[[np.ndarray], np.ndarray] | None = None
    ) -> np.ndarray:
        """(n, 6) final (t, s, theta, zeta, vpar, v) of a collisional trace.

        A Cartesian file's end points get their s from flux_label ((n, 3)
        cylindrical points -> (n,) s), as a Cartesian leg's do, and NaN
        angles.

        Raises
        ------
        ValueError
            If the file holds no speeds (it is not a collisional example's),
            or is Cartesian and no flux_label is given.
        """
        if self.speeds is None:
            raise ValueError(f"{self.path.name}: no {SPEED_COLUMN} column")
        trace = self.traces[UNSUFFIXED_TRACE]
        if self.coordinates == "boozer":
            return np.column_stack([trace, self.speeds])
        if flux_label is None:
            raise ValueError(f"{self.path.name}: Cartesian ends need a flux_label")
        xyz = trace[:, 1:4]
        rphiz = np.column_stack(
            (
                np.hypot(xyz[:, 0], xyz[:, 1]),
                np.arctan2(xyz[:, 1], xyz[:, 0]),
                xyz[:, 2],
            )
        )
        final = np.full((len(trace), 6), np.nan)
        final[:, 0], final[:, 1] = trace[:, 0], flux_label(rphiz)
        final[:, 4], final[:, 5] = trace[:, 4], self.speeds
        return final


def load_references(directory: Path = REFERENCES_DIR) -> list[Reference]:
    """Every reference run described in a directory (none if it is absent)."""
    return [
        Reference.from_entry(path.stem, bc.load_config(path))
        for path in sorted(directory.glob("*.yaml"))
    ]


def reference_for(benchmark: str, references: list[Reference]) -> Reference | None:
    """The reference run of a benchmark, if it has one.

    Raises
    ------
    ValueError
        If more than one reference run covers the benchmark (a page holds one
        comparison).
    """
    matches = [r for r in references if benchmark in r.particle_data]
    if len(matches) > 1:
        names = ", ".join(r.name for r in matches)
        raise ValueError(f"{benchmark}: several reference runs ({names})")
    return matches[0] if matches else None


def load_traces(ref: Reference, benchmark: str, n: int) -> ReferenceTraces | None:
    """The first n particles of a benchmark's reference file, or None if absent.

    Raises
    ------
    ValueError
        If the file holds fewer than n particles, or lacks a column.
    """
    path = ref.data_dir / ref.particle_data[benchmark]
    if not path.is_file():
        return None
    with open(path) as f:
        header = f.readline().strip().split(",")
    columns = {name: i for i, name in enumerate(header)}
    starts, coordinates = START_COLUMNS, "boozer"
    if all(c in columns for c in END_COLUMNS):  # a collisional example's file
        trace_columns = {UNSUFFIXED_TRACE: list(END_COLUMNS)}
        speed: list[str] = [SPEED_COLUMN]
    elif all(c in columns for c in CARTESIAN_END_COLUMNS):  # ... in Cartesian
        trace_columns = {UNSUFFIXED_TRACE: list(CARTESIAN_END_COLUMNS)}
        speed = [SPEED_COLUMN]
        starts, coordinates = CARTESIAN_START_COLUMNS, "cartesian"
    else:
        trace_columns = {
            name: [f"{c}_{suffix}" for c in END_COLUMNS]
            for name, suffix in TRACES.items()
        }
        speed = []
    needed = [*starts, *speed] + [c for names in trace_columns.values() for c in names]
    if missing := [c for c in needed if c not in columns]:
        raise ValueError(f"{path.name}: no column(s) {', '.join(missing)}")
    rows = np.loadtxt(path, delimiter=",", skiprows=1, max_rows=n, ndmin=2)
    if len(rows) < n:
        raise ValueError(
            f"{path.name}: {len(rows)} particles, the benchmark traces {n}"
        )
    return ReferenceTraces(
        path=path,
        sha256=sha256_of(path),
        starts=rows[:, [columns[c] for c in starts]],
        traces={
            name: rows[:, [columns[c] for c in names]]
            for name, names in trace_columns.items()
        },
        speeds=rows[:, columns[SPEED_COLUMN]] if speed else None,
        coordinates=coordinates,
    )


def table(
    ref: Reference,
    data: ReferenceTraces,
    labels: list[str],
    traces: list[tuple[np.ndarray, np.ndarray]],
    tmax: float,
) -> str:
    """Markdown comparison of each machine's traces with the reference run's.

    Parameters
    ----------
    ref, data : Reference, ReferenceTraces
        The reference run and its first n particles of this benchmark.
    labels : list[str]
        Machine labels, one per entry of ``traces``.
    traces : list[tuple[np.ndarray, np.ndarray]]
        Per machine, its (CPU, GPU) validation final states, (n, 5) each.
    tmax : float
        Validation tracing time [s].

    Returns
    -------
    str
        A table (cells as physics_check.describe), then a line comparing the
        reference's own double and single traces, the scale of disagreement
        roundoff alone produces, and a line naming the data used.
    """
    double, single = data.traces["double"], data.traces["single"]
    lab = ref.label
    rows = [
        f"| Machine | {lab} double vs CPU | {lab} double vs GPU "
        f"| {lab} single vs GPU |",
        "| --- | --- | --- | --- |",
    ]
    for label, (cpu, gpu) in zip(labels, traces, strict=True):
        cells = [
            phys.describe(phys.compare(a, b, tmax))
            for a, b in ((double, cpu), (double, gpu), (single, gpu))
        ]
        rows.append(f"| {label} | {' | '.join(cells)} |")
    floor = phys.describe(phys.compare(double, single, tmax))
    n = len(double)
    floor_note = f"{lab} double vs {lab} single, the same {n:,} particles: {floor}."
    return "\n\n".join(
        [
            "\n".join(rows),
            "\n".join(wrap(floor_note, PROSE_WIDTH, break_on_hyphens=False)),
            reference_note(ref, data, n),
        ]
    )


def reference_note(ref: Reference, data: "ReferenceTraces", n: int) -> str:
    """The note under a reference comparison naming the run's file, wrapped."""
    note = (
        f"Reference: the first {n:,} particles of `{data.path.name}` "
        f"(sha256 `{data.sha256[:12]}`), {ref.description}."
    )
    return "\n".join(wrap(note, PROSE_WIDTH, break_on_hyphens=False))


def sha256_of(path: Path) -> str:
    """Hex SHA-256 of a file, streamed rather than read whole."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
