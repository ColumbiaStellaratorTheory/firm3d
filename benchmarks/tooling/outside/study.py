"""The outside-code study's config, typed at load.

Each case traces one benchmark's markers, in its field, with the same loss
definition (crossing s = 1) and tracing time, with codes other than FIRM3D,
and compares them with FIRM3D's filed traces of the same markers. The
config (benchmarks/studies/outside-code/config.yaml) holds every parameter;
this module checks it and types it, so that a misspelt key fails at load.

A case's benchmark is a suite benchmark (by name) or a benchmark-format
config of the study's own (a path ending in .yaml, relative to
benchmarks/), traced by the suite's legs by hand. SIMPLE reads the case's
field either as a Boozer chartmap of its booz_xform file (``chartmap``) or
straight from its VMEC file (``wout``).
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tooling import common as bc
from tooling import config
from tooling.outside import simple

STUDY_KEYS = {"description", "simple", "ascot", "cases"}
ASCOT_KEYS = {"repository", "commit", "threads"}
SIMPLE_KEYS = {"repository", "commit", "threads", "namelist"}
CASE_KEYS = {
    "benchmark",
    "nparticles",
    "tmax_s",
    "prompt_s",
    "ensemble_sha256",
    "firm3d",
    "simple_field",
    "chartmap",
    "vmec_inversion",
    "simple_runs",
    "ascot",
    "comparisons",
}
CASE_REQUIRED = CASE_KEYS - {"ensemble_sha256", "chartmap", "vmec_inversion", "ascot"}
CASE_ASCOT_KEYS = {"field", "options", "runs"}
ASCOT_RUN_KEYS = {"nparticles"}
SIMPLE_FIELDS = ("chartmap", "wout")
CHARTMAP_KEYS = {"nrho", "ntheta", "nzeta"}
INVERSION_KEYS = {"tol_m", "max_iter"}
SIMPLE_RUN_KEYS = {"namelist", "nparticles", "tmax_s", "chartmap"}
COMPARISON_KEYS = {"a", "b"}
# namelist keys the study sets from the case, never from a run's namelist
DERIVED_NAMELIST_KEYS = {
    "ntestpart",
    "trace_time",
    "n_d",
    "n_e",
    "particle_energy_eV",
    "facE_al",
    "field_input",
    "coord_input",
    "netcdffile",
}
ELEMENTARY_CHARGE_C = 1.602176634e-19
CHARGE_NUMBER_RTOL = 1e-9  # how far charge / e may be from an integer


class StudyConfigError(ValueError):
    """The study's config is malformed: a key missing, unknown, or invalid."""


@dataclass(frozen=True)
class Chartmap:
    """The grid SIMPLE's booz_xform converter tabulates the field on."""

    nrho: int  # uniform rho = sqrt(s) points, dimensionless
    ntheta: int  # poloidal points, endpoint excluded, dimensionless
    nzeta: int  # toroidal points per field period, endpoint excluded, dimensionless

    @classmethod
    def from_entry(cls, where: str, entry: Any) -> "Chartmap":
        """Build from a ``chartmap`` entry.

        Raises
        ------
        StudyConfigError
            On a missing or unknown key, or a grid of fewer than 4 points.
        """
        check_keys(where, entry, CHARTMAP_KEYS, CHARTMAP_KEYS)
        grid = cls(int(entry["nrho"]), int(entry["ntheta"]), int(entry["nzeta"]))
        if min(grid.nrho, grid.ntheta, grid.nzeta) < 4:
            raise StudyConfigError(f"{where}: grid {grid} too coarse for cubic splines")
        return grid

    def file_name(self, case: str) -> str:
        """The chartmap's file name, unique per case and grid."""
        return f"{case}_{self.nrho}x{self.ntheta}x{self.nzeta}.nc"


@dataclass(frozen=True)
class VmecInversion:
    """How markers' (R, phi, Z) are turned into VMEC (s, theta) for a wout field."""

    tol_m: float  # distance a start is found to [m]
    max_iter: int  # Newton iterations at most, dimensionless


@dataclass(frozen=True)
class SimpleRun:
    """One SIMPLE trace of a case's first ``nparticles`` markers."""

    name: str
    namelist: dict[str, Any]  # the run's own settings, over the study's
    nparticles: int  # markers, dimensionless
    tmax_s: float  # tracing time [s]
    chartmap: Chartmap | None  # the chartmap grid; None for a wout field


@dataclass(frozen=True)
class Comparison:
    """Two traces of a case's markers; b is compared against a."""

    a: str
    b: str


@dataclass(frozen=True)
class Case:
    """One benchmark's markers, traced by FIRM3D and by outside codes."""

    name: str
    benchmark: str  # suite benchmark name, or a config path relative to benchmarks/
    nparticles: int  # markers, the first of the benchmark's ensemble
    tmax_s: float  # tracing time [s]
    prompt_s: float  # losses before this are compared marker by marker [s]
    ensemble_sha256: str | None  # digest the markers must have, if filed before
    firm3d: dict[str, Path]  # label -> final states of a filed FIRM3D trace
    simple_field: str  # one of SIMPLE_FIELDS
    vmec_inversion: VmecInversion | None  # for a wout field
    simple_runs: dict[str, SimpleRun]
    ascot: "AscotCase | None"  # ASCOT5's field, options and runs, if it traces the case
    comparisons: list[Comparison]

    @classmethod
    def from_entry(cls, name: str, entry: Any) -> "Case":
        """Build from the study's ``cases`` entry.

        Raises
        ------
        StudyConfigError
            On a missing or unknown key, an unknown SIMPLE field, a chartmap
            or inversion section missing from (or given to) the field that
            needs (or ignores) it, a run of more markers or a longer time
            than the case, or a comparison of a trace the case does not have.
        """
        where = f"case {name}"
        check_keys(where, entry, CASE_KEYS, CASE_REQUIRED)
        nparticles, tmax_s = int(entry["nparticles"]), float(entry["tmax_s"])
        prompt_s = float(entry["prompt_s"])
        if nparticles < 1 or not 0 < prompt_s < tmax_s < math.inf:
            raise StudyConfigError(
                f"{where}: need nparticles > 0, 0 < prompt_s < tmax_s"
            )
        field = str(entry["simple_field"])
        if field not in SIMPLE_FIELDS:
            raise StudyConfigError(f"{where}: simple_field {field!r}")
        on_chartmap = field == "chartmap"
        if on_chartmap != ("chartmap" in entry) or on_chartmap == (
            "vmec_inversion" in entry
        ):
            raise StudyConfigError(
                f"{where}: a chartmap field needs a chartmap grid, a wout field "
                "a vmec_inversion section, and neither the other's"
            )
        grid = (
            Chartmap.from_entry(f"{where} chartmap", entry["chartmap"])
            if on_chartmap
            else None
        )
        inversion = (
            None if on_chartmap else vmec_inversion(where, entry["vmec_inversion"])
        )
        firm3d = {str(k): bc.BENCH_DIR / str(v) for k, v in entry["firm3d"].items()}
        runs = {
            str(k): simple_run(f"{where} run {k}", str(k), v, grid, nparticles, tmax_s)
            for k, v in entry["simple_runs"].items()
        }
        ascot = None if "ascot" not in entry else ascot_case(where, entry, nparticles)
        ascot_runs = set() if ascot is None else set(ascot.runs)
        names = [*firm3d, *runs, *ascot_runs]
        if len(names) != len(set(names)):
            raise StudyConfigError(f"{where}: a trace name is used twice in {names}")
        comparisons = []
        for i, c in enumerate(entry["comparisons"]):
            check_keys(f"{where} comparison {i}", c, COMPARISON_KEYS, COMPARISON_KEYS)
            traces = set(names)
            if c["a"] not in traces or c["b"] not in traces or c["a"] == c["b"]:
                raise StudyConfigError(
                    f"{where} comparison {i}: needs two of its traces, got "
                    f"{c['a']!r} and {c['b']!r}"
                )
            comparisons.append(Comparison(str(c["a"]), str(c["b"])))
        digest = entry.get("ensemble_sha256")
        return cls(
            name=name,
            benchmark=str(entry["benchmark"]),
            nparticles=nparticles,
            tmax_s=tmax_s,
            prompt_s=prompt_s,
            ensemble_sha256=None if digest is None else str(digest),
            firm3d=firm3d,
            simple_field=field,
            vmec_inversion=inversion,
            simple_runs=runs,
            ascot=ascot,
            comparisons=comparisons,
        )

    def benchmark_config(self) -> config.BenchmarkConfig:
        """The benchmark's config, checked: a suite benchmark's or the study's own."""
        if self.benchmark.endswith(".yaml"):
            return config.load(bc.BENCH_DIR / self.benchmark)
        return config.load(bc.config_path(self.benchmark))

    def field_file(self, run: SimpleRun) -> str:
        """The file SIMPLE reads the field from, by name in its run folder."""
        if run.chartmap is not None:
            return run.chartmap.file_name(self.name)
        return Path(self.benchmark_config().equilibrium_file()).name


def vmec_inversion(where: str, entry: Any) -> VmecInversion:
    """A case's ``vmec_inversion`` section.

    Raises
    ------
    StudyConfigError
        On a missing or unknown key, or a non-positive value.
    """
    check_keys(f"{where} vmec_inversion", entry, INVERSION_KEYS, INVERSION_KEYS)
    out = VmecInversion(float(entry["tol_m"]), int(entry["max_iter"]))
    if not 0 < out.tol_m < math.inf or out.max_iter < 1:
        raise StudyConfigError(f"{where} vmec_inversion: values must be > 0")
    return out


def simple_run(
    where: str,
    name: str,
    entry: Any,
    grid: Chartmap | None,
    nparticles: int,
    tmax_s: float,
) -> SimpleRun:
    """A case's SIMPLE run, its markers, time and grid defaulting to the case's.

    Raises
    ------
    StudyConfigError
        On a missing or unknown key, a namelist key the study derives, a
        chartmap grid on a wout field, or more markers or a longer time than
        the case's.
    """
    check_keys(where, entry, SIMPLE_RUN_KEYS, {"namelist"})
    namelist = dict(entry["namelist"])
    if derived := set(namelist) & DERIVED_NAMELIST_KEYS:
        raise StudyConfigError(f"{where}: the study sets {sorted(derived)} itself")
    if "chartmap" in entry and grid is None:
        raise StudyConfigError(f"{where}: a chartmap grid for a wout field")
    run = SimpleRun(
        name=name,
        namelist=namelist,
        nparticles=int(entry.get("nparticles", nparticles)),
        tmax_s=float(entry.get("tmax_s", tmax_s)),
        chartmap=(
            Chartmap.from_entry(f"{where} chartmap", entry["chartmap"])
            if "chartmap" in entry
            else grid
        ),
    )
    if not 0 < run.nparticles <= nparticles or not 0 < run.tmax_s <= tmax_s:
        raise StudyConfigError(f"{where}: needs 0 < markers and time <= the case's")
    return run


@dataclass(frozen=True)
class AscotCase:
    """How ASCOT5 traces a case: a5py's vmec_sts field from the case's wout
    file, the options over a5py's defaults, and runs of the first markers."""

    field: dict[str, Any]  # vmec_sts keyword arguments (grid, psipad, psifill_factor)
    options: dict[str, Any]  # ASCOT5 options over a5py's defaults
    runs: dict[str, int]  # run name -> markers, dimensionless


def ascot_case(where: str, entry: dict[str, Any], nparticles: int) -> AscotCase:
    """A case's ``ascot`` section.

    Raises
    ------
    StudyConfigError
        On a missing or unknown key, a chartmap field (ASCOT5 reads a wout
        file), or a run of more markers than the case's.
    """
    section = entry["ascot"]
    check_keys(f"{where} ascot", section, CASE_ASCOT_KEYS, CASE_ASCOT_KEYS)
    if entry["simple_field"] != "wout":
        raise StudyConfigError(f"{where} ascot: ASCOT5 needs the case's wout file")
    runs = {}
    for name, run in section["runs"].items():
        check_keys(f"{where} ascot run {name}", run, ASCOT_RUN_KEYS, set())
        runs[str(name)] = int(run.get("nparticles", nparticles))
        if not 0 < runs[str(name)] <= nparticles:
            raise StudyConfigError(
                f"{where} ascot run {name}: 0 < markers <= the case's"
            )
    return AscotCase(dict(section["field"]), dict(section["options"]), runs)


@dataclass(frozen=True)
class AscotCode:
    """ASCOT5, pinned."""

    repository: str
    commit: str  # the commit ascot5_main and libascot were built from
    threads: int  # OpenMP threads: execution only


@dataclass(frozen=True)
class SimpleCode:
    """SIMPLE, pinned, and the settings every run shares."""

    repository: str
    commit: str  # the commit simple.x was built from
    threads: int  # OpenMP threads: execution only, not what a run computes
    namelist: dict[str, Any]  # &config settings of every run


@dataclass(frozen=True)
class Study:
    """The outside-code study (benchmarks/studies/outside-code/config.yaml)."""

    description: str
    simple: SimpleCode
    ascot: AscotCode
    cases: dict[str, Case]

    @classmethod
    def from_config(cls, cfg: Any) -> "Study":
        """Build from the parsed YAML, checking every key.

        Raises
        ------
        StudyConfigError
            On a missing or unknown key anywhere, or a shared namelist key the
            study derives from the case.
        """
        check_keys("study", cfg, STUDY_KEYS, STUDY_KEYS)
        sc = cfg["simple"]
        check_keys("simple", sc, SIMPLE_KEYS, SIMPLE_KEYS)
        if derived := set(sc["namelist"]) & DERIVED_NAMELIST_KEYS:
            raise StudyConfigError(f"simple namelist: the study sets {sorted(derived)}")
        code = SimpleCode(
            repository=str(sc["repository"]),
            commit=str(sc["commit"]),
            threads=int(sc["threads"]),
            namelist=dict(sc["namelist"]),
        )
        ac = cfg["ascot"]
        check_keys("ascot", ac, ASCOT_KEYS, ASCOT_KEYS)
        return cls(
            description=str(cfg["description"]),
            simple=code,
            ascot=AscotCode(
                str(ac["repository"]), str(ac["commit"]), int(ac["threads"])
            ),
            cases={str(k): Case.from_entry(str(k), v) for k, v in cfg["cases"].items()},
        )


def simple_namelist(
    study: Study, case: Case, run: SimpleRun, particle: bc.Particle
) -> dict[str, Any]:
    """The full &config of a SIMPLE run: shared settings, the run's own, and
    what the case fixes (markers, time, particle, field).

    Raises
    ------
    StudyConfigError
        If the particle's charge is not a whole number of elementary charges.
    """
    charge_number = particle.charge / ELEMENTARY_CHARGE_C
    if not math.isclose(
        charge_number, round(charge_number), rel_tol=CHARGE_NUMBER_RTOL
    ):
        raise StudyConfigError(f"charge {particle.charge} C is not a multiple of e")
    field = case.field_file(run)
    return {
        **study.simple.namelist,
        **run.namelist,
        "ntestpart": run.nparticles,
        "trace_time": run.tmax_s,
        "n_d": simple.mass_number(particle.mass),
        "n_e": int(round(charge_number)),
        "particle_energy_eV": simple.energy_ev(particle.energy),
        "facE_al": 1.0,
        "field_input": field,
        "coord_input": field,
    }


def check_keys(where: str, entry: Any, allowed: set[str], required: set[str]) -> None:
    """Raise StudyConfigError unless entry is a mapping with the required
    keys and no others."""
    if not isinstance(entry, dict):
        raise StudyConfigError(f"{where}: expected a section of keys, got {entry!r}")
    if missing := required - set(entry):
        raise StudyConfigError(f"{where}: missing key(s) {sorted(missing)}")
    if unknown := set(entry) - allowed:
        raise StudyConfigError(f"{where}: unknown key(s) {sorted(unknown)}")
