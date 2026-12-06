"""The outside-code study's config, typed at load.

Each case traces one benchmark's markers, in its field, with the same loss
definition (crossing s = 1) and tracing time, with codes other than FIRM3D,
and compares them with FIRM3D's filed traces of the same markers. The
config (benchmarks/studies/outside-code/config.yaml) holds every parameter;
this module checks it and types it, so that a misspelt key fails at load.
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tooling import common as bc
from tooling import config
from tooling.outside import simple

STUDY_KEYS = {"description", "simple", "cases"}
SIMPLE_KEYS = {"repository", "commit", "threads", "namelist"}
CASE_KEYS = {
    "benchmark",
    "nparticles",
    "tmax_s",
    "prompt_s",
    "ensemble_sha256",
    "firm3d",
    "chartmap",
    "simple_runs",
    "comparisons",
}
CHARTMAP_KEYS = {"nrho", "ntheta", "nzeta"}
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
class SimpleRun:
    """One SIMPLE trace of a case's first ``nparticles`` markers."""

    name: str
    namelist: dict[str, Any]  # the run's own settings, over the study's
    nparticles: int  # markers, dimensionless
    tmax_s: float  # tracing time [s]
    chartmap: Chartmap


@dataclass(frozen=True)
class Comparison:
    """Two traces of a case's markers; b is compared against a."""

    a: str
    b: str


@dataclass(frozen=True)
class Case:
    """One benchmark's markers, traced by FIRM3D and by outside codes."""

    name: str
    benchmark: str  # the suite benchmark whose field, particle and markers it uses
    nparticles: int  # markers, the first of the benchmark's ensemble
    tmax_s: float  # tracing time [s]
    prompt_s: float  # losses before this are compared marker by marker [s]
    ensemble_sha256: str  # digest of the nparticles markers, as the filed traces'
    firm3d: dict[str, Path]  # label -> final states of a filed FIRM3D trace
    simple_runs: dict[str, SimpleRun]
    comparisons: list[Comparison]

    @classmethod
    def from_entry(cls, name: str, entry: Any) -> "Case":
        """Build from the study's ``cases`` entry.

        Raises
        ------
        StudyConfigError
            On a missing or unknown key, a run of more markers or a longer
            time than the case, a FIRM3D trace file that does not exist, or
            a comparison of a trace the case does not have.
        """
        check_keys(f"case {name}", entry, CASE_KEYS, CASE_KEYS)
        nparticles, tmax_s = int(entry["nparticles"]), float(entry["tmax_s"])
        prompt_s = float(entry["prompt_s"])
        if nparticles < 1 or not 0 < prompt_s < tmax_s < math.inf:
            raise StudyConfigError(
                f"case {name}: need nparticles > 0, 0 < prompt_s < tmax_s"
            )
        firm3d = {str(k): bc.BENCH_DIR / str(v) for k, v in entry["firm3d"].items()}
        for label, path in firm3d.items():
            if not path.is_file():
                raise StudyConfigError(
                    f"case {name}: FIRM3D trace {label}: no file {path}"
                )
        grid = Chartmap.from_entry(f"case {name} chartmap", entry["chartmap"])
        runs = {
            str(k): simple_run(
                f"case {name} run {k}", str(k), v, grid, nparticles, tmax_s
            )
            for k, v in entry["simple_runs"].items()
        }
        if clash := set(runs) & set(firm3d):
            raise StudyConfigError(
                f"case {name}: {sorted(clash)} name both kinds of trace"
            )
        comparisons = []
        for i, c in enumerate(entry["comparisons"]):
            check_keys(
                f"case {name} comparison {i}", c, COMPARISON_KEYS, COMPARISON_KEYS
            )
            traces = set(firm3d) | set(runs)
            if c["a"] not in traces or c["b"] not in traces or c["a"] == c["b"]:
                raise StudyConfigError(
                    f"case {name} comparison {i}: needs two of its traces, got "
                    f"{c['a']!r} and {c['b']!r}"
                )
            comparisons.append(Comparison(str(c["a"]), str(c["b"])))
        return cls(
            name=name,
            benchmark=str(entry["benchmark"]),
            nparticles=nparticles,
            tmax_s=tmax_s,
            prompt_s=prompt_s,
            ensemble_sha256=str(entry["ensemble_sha256"]),
            firm3d=firm3d,
            simple_runs=runs,
            comparisons=comparisons,
        )

    def benchmark_config(self) -> config.BenchmarkConfig:
        """The suite benchmark's config, checked."""
        return config.load(bc.config_path(self.benchmark))


def simple_run(
    where: str, name: str, entry: Any, grid: Chartmap, nparticles: int, tmax_s: float
) -> SimpleRun:
    """A case's SIMPLE run, its markers, time and grid defaulting to the case's.

    Raises
    ------
    StudyConfigError
        On a missing or unknown key, a namelist key the study derives, or more
        markers or a longer time than the case's.
    """
    check_keys(where, entry, SIMPLE_RUN_KEYS, {"namelist"})
    namelist = dict(entry["namelist"])
    if derived := set(namelist) & DERIVED_NAMELIST_KEYS:
        raise StudyConfigError(f"{where}: the study sets {sorted(derived)} itself")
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
        simple = SimpleCode(
            repository=str(sc["repository"]),
            commit=str(sc["commit"]),
            threads=int(sc["threads"]),
            namelist=dict(sc["namelist"]),
        )
        return cls(
            description=str(cfg["description"]),
            simple=simple,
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
    chartmap = run.chartmap.file_name(case.name)
    return {
        **study.simple.namelist,
        **run.namelist,
        "ntestpart": run.nparticles,
        "trace_time": run.tmax_s,
        "n_d": simple.mass_number(particle.mass),
        "n_e": int(round(charge_number)),
        "particle_energy_eV": simple.energy_ev(particle.energy),
        "facE_al": 1.0,
        "field_input": chartmap,
        "coord_input": chartmap,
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
