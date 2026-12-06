"""The loss-convergence study: its config, and the analysis of its runs.

A loss benchmark compares the CPU tracer (float64, its field interpolant,
its ODE tolerance) with the Metal GPU (float32, its tricubic table, its
tolerance) and sees one difference, the sum of four error sources. The study
traces one benchmark's markers again with one source changed at a time, so
that each pair of runs isolates a source: the field's resolution, the
tolerance, or the backend (float32 against float64). A run with its markers
nudged by a float32 roundoff measures the floor, how many fates flip from
any perturbation at all, against which every other pair is read.

Everything here is pure: the runs (tooling/convergence/run.py) write final
states, and report.py loads them and calls these functions.
"""

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.stats import beta

from tooling import common as bc
from tooling.analysis import physics_check as phys

BACKENDS = ("cpu", "metal")
# CONFIDENCE of the loss fraction's interval, as the physics check's
CONFIDENCE = phys.CONFIDENCE
STUDY_KEYS = {"description", "field_error", "cases"}
FIELD_ERROR_KEYS = {"npoints", "s_min", "seed"}
CASE_KEYS = {"benchmark", "nparticles", "tmax_s", "scan_tol", "runs", "comparisons"}
RUN_KEYS = {"backend", "resolution", "tol", "table_from", "nudge_s_rel", "ranks"}
REQUIRED_RUN_KEYS = {"backend", "resolution", "tol"}
COMPARISON_KEYS = {"a", "b", "isolates"}


class StudyConfigError(ValueError):
    """The study's config is malformed: a key missing, unknown, or invalid."""


@dataclass(frozen=True)
class FieldError:
    """Where the field error of each GPU table is measured.

    Points are uniform in (s, theta, zeta), s in [s_min, 1]: the axis,
    where d|B|/ds diverges as s^(-1/2), is left out, as no marker stays
    there.
    """

    npoints: int  # evaluation points, dimensionless
    s_min: float  # smallest normalised toroidal flux of a point, dimensionless
    seed: int  # RNG seed of the points

    def points(self) -> np.ndarray:
        """The (npoints, 3) float64 (s, theta, zeta) evaluation points."""
        rng = np.random.default_rng(self.seed)
        return np.column_stack(
            (
                rng.uniform(self.s_min, 1.0, self.npoints),
                rng.uniform(0.0, 2.0 * np.pi, self.npoints),
                rng.uniform(0.0, 2.0 * np.pi, self.npoints),
            )
        )


@dataclass(frozen=True)
class RunSpec:
    """One trace of a case's markers.

    ``resolution`` is the cells per dimension of the field the run traces:
    the CPU's interpolant, or the GPU's table. A GPU table is built from the
    radial interpolant (the exact field, up to its radial splines) unless
    ``table_from`` says interpolated_field, the CPU's interpolant at the same
    resolution, as alpha-loss-wistell-a builds it. ``nudge_s_rel`` scales
    every marker's starting s by (1 + nudge_s_rel); ``ranks`` is the CPU
    run's MPI ranks, which do not change what it computes.
    """

    name: str
    backend: str
    resolution: int  # cells per dimension, dimensionless
    tol: float  # ODE tolerance, abstol = reltol, dimensionless
    table_from: str = "radial_interpolant"
    nudge_s_rel: float = 0.0  # relative change of the starting s, dimensionless
    ranks: int = 1

    @classmethod
    def from_entry(cls, name: str, entry: dict[str, Any]) -> "RunSpec":
        """Build from a case's ``runs`` entry, checking every key.

        Raises
        ------
        StudyConfigError
            On a missing or unknown key, an unknown backend or table source,
            a table source or ranks given to the backend that ignores it, or
            a non-positive resolution or tolerance.
        """
        _check_keys(f"run {name}", entry, RUN_KEYS, REQUIRED_RUN_KEYS)
        spec = cls(
            name=name,
            backend=str(entry["backend"]),
            resolution=int(entry["resolution"]),
            tol=float(entry["tol"]),
            table_from=str(entry.get("table_from", "radial_interpolant")),
            nudge_s_rel=float(entry.get("nudge_s_rel", 0.0)),
            ranks=int(entry.get("ranks", 1)),
        )
        if spec.backend not in BACKENDS:
            raise StudyConfigError(f"run {name}: backend {spec.backend!r}")
        if spec.table_from not in bc.GPU_TABLE_SOURCES:
            raise StudyConfigError(f"run {name}: table_from {spec.table_from!r}")
        if spec.backend == "cpu" and "table_from" in entry:
            raise StudyConfigError(f"run {name}: a CPU run has no GPU table")
        if spec.backend == "metal" and "ranks" in entry:
            raise StudyConfigError(f"run {name}: a Metal run has no MPI ranks")
        if spec.resolution < 1 or not 0 < spec.tol < math.inf or spec.ranks < 1:
            raise StudyConfigError(f"run {name}: resolution, tol and ranks must be > 0")
        return spec

    def benchmark_config(self, base: dict[str, Any]) -> dict[str, Any]:
        """The base benchmark's config with this run's field and tolerance,
        as the suite's legs and tooling.common read a config."""
        cfg = {k: v for k, v in base.items() if k not in ("interpolation", "tracing")}
        cfg["interpolation"] = {**base["interpolation"], "resolution": self.resolution}
        cfg["tracing"] = {**base["tracing"], "tol": self.tol}
        cfg["gpu_table_from"] = self.table_from
        return cfg


@dataclass(frozen=True)
class ComparisonSpec:
    """Two runs that differ in one error source; b is compared against a."""

    a: str
    b: str
    isolates: str  # the error source, as the tables name it


@dataclass(frozen=True)
class Case:
    """One benchmark's markers, traced by every run of the case."""

    name: str
    benchmark: str  # the suite benchmark whose field, particle and markers it uses
    nparticles: int  # markers, the first of the benchmark's ensemble
    tmax_s: float  # tracing time [s]
    scan_tol: float  # tolerance of the resolution scans, dimensionless
    runs: dict[str, RunSpec]
    comparisons: list[ComparisonSpec] = field(default_factory=list)

    @classmethod
    def from_entry(cls, name: str, entry: dict[str, Any]) -> "Case":
        """Build from the study's ``cases`` entry.

        Raises
        ------
        StudyConfigError
            On a missing or unknown key, no runs, or a comparison of a run
            the case does not have, or of a run with itself.
        """
        _check_keys(f"case {name}", entry, CASE_KEYS, CASE_KEYS)
        if not entry["runs"]:
            raise StudyConfigError(f"case {name}: no runs")
        runs = {k: RunSpec.from_entry(k, v) for k, v in entry["runs"].items()}
        comparisons = []
        for i, c in enumerate(entry["comparisons"]):
            _check_keys(
                f"case {name} comparison {i}", c, COMPARISON_KEYS, COMPARISON_KEYS
            )
            if c["a"] not in runs or c["b"] not in runs or c["a"] == c["b"]:
                raise StudyConfigError(
                    f"case {name} comparison {i}: needs two of its runs, got "
                    f"{c['a']!r} and {c['b']!r}"
                )
            comparisons.append(ComparisonSpec(c["a"], c["b"], str(c["isolates"])))
        return cls(
            name=name,
            benchmark=str(entry["benchmark"]),
            nparticles=int(entry["nparticles"]),
            tmax_s=float(entry["tmax_s"]),
            scan_tol=float(entry["scan_tol"]),
            runs=runs,
            comparisons=comparisons,
        )


@dataclass(frozen=True)
class Study:
    """The study's config (benchmarks/studies/loss-convergence/config.yaml)."""

    description: str
    field_error: FieldError
    cases: dict[str, Case]

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "Study":
        """Build from the parsed YAML, checking every key.

        Raises
        ------
        StudyConfigError
            On a missing or unknown key anywhere in the config.
        """
        _check_keys("study", cfg, STUDY_KEYS, STUDY_KEYS)
        fe = cfg["field_error"]
        _check_keys("field_error", fe, FIELD_ERROR_KEYS, FIELD_ERROR_KEYS)
        return cls(
            description=str(cfg["description"]),
            field_error=FieldError(
                int(fe["npoints"]), float(fe["s_min"]), int(fe["seed"])
            ),
            cases={k: Case.from_entry(k, v) for k, v in cfg["cases"].items()},
        )


def _check_keys(where: str, entry: Any, allowed: set[str], required: set[str]) -> None:
    """Raise StudyConfigError unless entry is a mapping with the required
    keys and no others."""
    if not isinstance(entry, dict):
        raise StudyConfigError(f"{where}: expected a section of keys, got {entry!r}")
    if missing := required - set(entry):
        raise StudyConfigError(f"{where}: missing key(s) {sorted(missing)}")
    if unknown := set(entry) - allowed:
        raise StudyConfigError(f"{where}: unknown key(s) {sorted(unknown)}")


def ensemble_digest(points: np.ndarray, vpar: np.ndarray) -> str:
    """SHA-256 of an ensemble's starting state, to check that every run of
    a case traced the same markers.

    Parameters
    ----------
    points : np.ndarray
        (n, 3) float64 starting (s, theta, zeta).
    vpar : np.ndarray
        (n,) float64 starting parallel speeds [m/s].
    """
    h = hashlib.sha256(np.ascontiguousarray(points, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(vpar, dtype=np.float64).tobytes())
    return h.hexdigest()


def nudged(points: np.ndarray, nudge_s_rel: float) -> np.ndarray:
    """A copy of points with each starting s scaled by (1 + nudge_s_rel).

    Parameters
    ----------
    points : np.ndarray
        (n, 3) float64 starting (s, theta, zeta).
    nudge_s_rel : float
        Relative change of s, dimensionless.
    """
    out = points.copy()
    out[:, 0] *= 1.0 + nudge_s_rel
    return out


@dataclass(frozen=True)
class LossFraction:
    """Markers lost by one run, with the exact binomial interval."""

    n_lost: int
    nparticles: int
    low: float  # CONFIDENCE interval on the loss fraction
    high: float

    @property
    def fraction(self) -> float:
        return self.n_lost / self.nparticles


def loss_fraction(final_states: np.ndarray, tmax: float) -> LossFraction:
    """The loss fraction of one run with its Clopper-Pearson interval.

    Parameters
    ----------
    final_states : np.ndarray
        (n, >=1) float64 final rows; column 0 is the final time [s],
        survivors' snapped onto tmax.
    tmax : float
        Tracing time [s].
    """
    n = final_states.shape[0]
    k = int(np.sum(bc.lost_mask(final_states[:, 0], tmax)))
    return LossFraction(k, n, *clopper_pearson(k, n, CONFIDENCE))


def clopper_pearson(k: int, n: int, confidence: float) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval on a binomial proportion k / n.

    Raises
    ------
    ValueError
        If not 0 <= k <= n with n > 0, or confidence is not in (0, 1).
    """
    if n <= 0 or not 0 <= k <= n or not 0 < confidence < 1:
        raise ValueError(f"no interval for k={k}, n={n}, confidence={confidence}")
    alpha = 1.0 - confidence
    low = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return low, high


def check_same_markers(digests: dict[str, str]) -> None:
    """Fail unless every run of a case started from the same markers.

    Parameters
    ----------
    digests : dict[str, str]
        Run name -> ensemble_digest of its markers before any nudge.

    Raises
    ------
    ValueError
        Naming the runs whose markers differ from the first run's.
    """
    if not digests:
        return
    first, ref = next(iter(digests.items()))
    if odd := sorted(k for k, d in digests.items() if d != ref):
        raise ValueError(f"runs {odd} traced other markers than {first}")


def compare_runs(
    finals: dict[str, np.ndarray], comparisons: list[ComparisonSpec], tmax: float
) -> list[tuple[ComparisonSpec, phys.Comparison]]:
    """The physics check of each comparison whose two runs are present.

    Parameters
    ----------
    finals : dict[str, np.ndarray]
        Run name -> (n, 5) float64 final states (t, s, theta, zeta, vpar).
    comparisons : list[ComparisonSpec]
        The pairs to compare; a pair missing a run is left out.
    tmax : float
        Tracing time [s].
    """
    return [
        (c, phys.compare(finals[c.a], finals[c.b], tmax))
        for c in comparisons
        if c.a in finals and c.b in finals
    ]


def column_errors(approx: np.ndarray, exact: np.ndarray) -> dict[str, list[float]]:
    """Per-column relative error of a field evaluation, scaled by the
    column's largest magnitude (as tests/field/test_metal.py scales it).

    Parameters
    ----------
    approx, exact : np.ndarray
        (npoints, ncols) evaluations of the same columns at the same points.

    Returns
    -------
    dict[str, list[float]]
        ``max`` and ``rms`` of each column's scaled error.

    Raises
    ------
    ValueError
        If the shapes differ.
    """
    if approx.shape != exact.shape:
        raise ValueError(
            f"evaluations differ in shape: {approx.shape} vs {exact.shape}"
        )
    scale = np.max(np.abs(exact), axis=0)
    err = np.abs(approx.astype(np.float64) - exact) / np.where(scale > 0, scale, 1.0)
    return {
        "max": np.max(err, axis=0).tolist(),
        "rms": np.sqrt(np.mean(err**2, axis=0)).tolist(),
    }
