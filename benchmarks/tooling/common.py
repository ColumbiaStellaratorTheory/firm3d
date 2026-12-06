"""Shared pieces of the CPU and Metal benchmark legs.

Config loading and validation, field setup, and fusion-birth sampling,
identical between the legs so that both tracers integrate the same markers
in the same field, and the loss legs' workload driver and results files.
"""

import json
import math
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from ruamel.yaml import YAML

from tooling import kinds
from tooling import machine as mach
from firm3d.field.boozermagneticfield import (
    BoozerRadialInterpolant,
    InterpolatedBoozerField,
    ShearAlfvenWavesSuperposition,
)
from firm3d.field.collisions import ThermalBackground
from firm3d.field.tracing_helpers import (
    initialize_position_profile,
    initialize_velocity_uniform,
)
from firm3d.saw.ae3d import AE3DEigenvector
from firm3d.trajectory_helpers import compute_loss_fraction
from firm3d.util.functions import sigmav
from firm3d.util.mpi import comm_world

if TYPE_CHECKING:  # tooling.config parses its sections with this module
    from tooling.config import BenchmarkConfig


@dataclass(frozen=True)
class Particle:
    """The traced species, as its benchmark config pins it."""

    mass: float  # [kg]
    charge: float  # [C]
    energy: float  # kinetic energy [J]

    @property
    def velocity(self) -> float:
        """Speed at the kinetic energy [m/s]."""
        return float(np.sqrt(2.0 * self.energy / self.mass))


def particle(cfg: dict[str, Any]) -> Particle:
    """The traced species from a config's ``particle`` section.

    Benchmarks pin it rather than take firm3d's constants, which change
    upstream (the alpha mass did, on 2026-10-31) and would shift every
    trajectory without changing any fingerprint.

    Raises
    ------
    ValueError
        If the config has no ``particle`` section, as configs written before
        the pinning (2026-11-17) did.
    """
    if "particle" not in cfg:
        raise ValueError(
            "the benchmark config has no particle section (mass_kg, charge_C, "
            "energy_J); configs from before 2026-11-17 took them from firm3d, "
            "whose alpha mass has since changed: run the -v2 benchmark instead"
        )
    p = cfg["particle"]
    return Particle(
        mass=float(p["mass_kg"]),
        charge=float(p["charge_C"]),
        energy=float(p["energy_J"]),
    )


# Survivor classification margin, relative to tmax. The GPU integrates time in
# float32 and stops at the first step boundary at or after tmax, so a survivor
# can finish exactly on float32(tmax), which sits ~2.2e-9 below the float64
# tmax at tmax = 1e-2 (one float32 ulp there is ~9.3e-10). 1e-6 is comfortably
# above that and far below any physical loss-time spacing.
# The benchmark suite's version, which every run records. make_plots.py
# plots only the runs of the current version, so that one table never mixes
# runs whose results or timings could differ for reasons other than the
# machine. Raise it, in the same commit, with any change that could move a
# run's results or timings: the Metal kernel or wrapper (beyond comments),
# the CPU or GPU tracers, the leg scripts' timed regions. Changes to a
# benchmark's config need no bump: the config's fingerprint retires its runs.
SUITE_VERSION = 3

# the repository, the benchmarks folder, and its suite: one folder per
# benchmark, holding its config.yaml, its page (README.md) and its plots/
REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "benchmarks"
SUITE_DIR = BENCH_DIR / "suite"


def input_path(name: str) -> str:
    """A config's input file (equilibrium, coils, eigenvector), given
    relative to the repository root, as a path that does not depend on the
    working directory. An absolute path is kept."""
    return str(REPO_ROOT / name)


def config_path(benchmark: str, suite_dir: Path = SUITE_DIR) -> Path:
    """Where a benchmark's config lives."""
    return suite_dir / benchmark / "config.yaml"


def suite_benchmarks(suite_dir: Path = SUITE_DIR) -> list[str]:
    """The benchmarks of the suite: every folder of it with a config, by name."""
    return sorted(p.parent.name for p in suite_dir.glob("*/config.yaml"))


TMAX_REL_TOL = 1e-6


def snap_survivor_times_inplace(res_tys: list[np.ndarray], tmax: float) -> None:
    """Snap final times within TMAX_REL_TOL of tmax onto tmax, mutating res_tys.

    Without this, strict float64 comparisons downstream (for example the
    ``t < times - 1e-15`` test in ``compute_loss_fraction``) count a float32
    survivor that landed exactly on float32(tmax) as a lost particle.

    Parameters
    ----------
    res_tys : list of np.ndarray
        Per-particle trajectory rows, shape (nsteps, >=1); column 0 is time [s].
    tmax : float
        Requested tracing time [s].
    """
    for ty in res_tys:
        if not lost_mask(ty[-1, 0], tmax):
            ty[-1, 0] = tmax


def load_config(path: Path) -> dict[str, Any]:
    """Load the benchmark configuration from YAML."""
    yaml = YAML(typ="safe")
    with open(path) as f:
        return yaml.load(f)


GPU_TABLE_SOURCES = ("interpolated_field", "radial_interpolant")


def enforce_vacuum(cfg: dict[str, Any]) -> bool:
    """Whether the equilibrium is traced as a vacuum field.

    A vacuum field makes both tracers integrate the simplified (gc_vac)
    equations; ``enforce_vacuum: false`` keeps the finite-beta terms, as
    upstream's gpu_boozer_finitebeta_tracing example does. Configs written
    before the key existed are vacuum ones.
    """
    return bool(cfg.get("enforce_vacuum", True))


def no_k(cfg: dict[str, Any]) -> bool:
    """Whether the equilibrium drops K, keeping the other finite-beta terms.

    ``no_K: true`` builds the radial interpolant with ``no_K=True``, as
    upstream's gpu_saw_nok_tracing example does, so the tracers integrate the
    no-K equations; it needs ``enforce_vacuum: false``. Absent, it is false.
    """
    return bool(cfg.get("no_K", False))


def gpu_table_from(cfg: dict[str, Any]) -> str:
    """What the Metal leg tabulates its field from, one of GPU_TABLE_SOURCES.

    ``interpolated_field`` is the interpolated equilibrium the CPU traces;
    ``radial_interpolant`` is the field behind it, as upstream's GPU examples
    tabulate. Configs written before the key existed use the former.

    Raises
    ------
    ValueError
        If the config names any other source.
    """
    source = cfg.get("gpu_table_from", "interpolated_field")
    if source not in GPU_TABLE_SOURCES:
        raise ValueError(
            f"gpu_table_from: {source!r} is not one of {', '.join(GPU_TABLE_SOURCES)}"
        )
    return source


def gpu_table_source(
    cfg: "BenchmarkConfig",
    bri: BoozerRadialInterpolant,
    field: InterpolatedBoozerField,
) -> BoozerRadialInterpolant | InterpolatedBoozerField:
    """The object a Metal leg tabulates, as the config's gpu_table_from says."""
    return field if cfg.gpu_table_from == "interpolated_field" else bri


# markers and tracing time [s] of each Metal leg's warm-up trace, which
# compiles the Metal pipelines before anything is timed
WARMUP_PARTICLES = 8
WARMUP_TMAX_S = 1e-7

# Each leg times an ensemble TIMING_REPEATS times (time_in_rounds): the Metal
# legs every ensemble, the CPU legs those of up to CPU_REPEAT_MAX_PARTICLES
# particles. Repeating the CPU's larger ones would add hours to a run; they
# gain repeats from repeat runs, which make_plots.py combines.
TIMING_REPEATS = 3
CPU_REPEAT_MAX_PARTICLES = 1000


def build_field(
    cfg: "BenchmarkConfig", comm: Any = None
) -> tuple[BoozerRadialInterpolant, InterpolatedBoozerField]:
    """Build the interpolated equilibrium both tracers share.

    The vacuum field is enforced unless the config says otherwise
    (enforce_vacuum), so that the CPU and GPU tracers integrate the same
    equations; ``no_K`` drops K from a finite-beta one.

    Parameters
    ----------
    cfg : BenchmarkConfig
        A benchmark config with an equilibrium and a resolution.
    comm : MPI communicator or None
        Passed through to the field build.

    Returns
    -------
    tuple[BoozerRadialInterpolant, InterpolatedBoozerField]
        The radial interpolant (which must stay alive) and the tabulated
        equilibrium at the configured resolution.
    """
    res = cfg.resolution()
    degree = cfg.interpolation.degree
    bri = BoozerRadialInterpolant(
        input_path(cfg.equilibrium_file()),
        degree,
        enforce_vacuum=cfg.enforce_vacuum,
        no_K=cfg.no_k,
        # given a VMEC wout file, it runs booz_xform; keep it from writing
        # boozmn.nc into the working directory (ignored for a boozmn file)
        write_boozmn=False,
        comm=comm,
    )
    # comm goes to the radial interpolant only, as in the upstream examples:
    # it parallelises over Fourier modes, so every rank's internal Allreduce
    # has the same buffer size. Passing comm here as well splits the grid
    # points across ranks, and the nested mode-sum Allreduces then disagree
    # in size between ranks (MPI_ERR_TRUNCATE / deadlock).
    field = InterpolatedBoozerField(
        bri,
        degree,
        ns_interp=res,
        ntheta_interp=res,
        nzeta_interp=res,
    )
    return bri, field


def reactivity(s: np.ndarray) -> np.ndarray:
    """D-T fusion reactivity profile of the birth distribution, unnormalised.

    Bader et al., Nucl. Fusion 61, 116060 (2021), as upstream's examples:
    density 1 - s^5 for both species, temperature 11.5 (1 - s) keV.
    """
    n_d = 1.0 - s**5
    temperature_kev = 11.5 * (1.0 - s)
    return n_d * n_d * sigmav(temperature_kev)


SAMPLING_SCHEMES = ("seeded", "global_seed")
SAMPLING_KEYS = {"scheme", "population"}


@dataclass(frozen=True)
class Sampling:
    """How a benchmark samples its particles (its config's ``sampling``).

    ``seeded`` (the default) passes the seed to firm3d's samplers, as
    upstream's Boozer examples do, so an ensemble of n is the first n of any
    larger one. ``global_seed`` reproduces upstream's SAW examples, which
    seed numpy's global generator once and then draw all positions, then all
    parallel speeds: the speeds of the first n particles then depend on how
    many positions were drawn before them, so the whole example population is
    drawn and the ensemble is its first n.
    """

    scheme: str
    population: int | None  # particles the example draws (global_seed only)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "Sampling":
        """The config's sampling; a missing section is ``seeded``.

        Raises
        ------
        ValueError
            On an empty section, an unknown key or scheme, or a population
            missing from (or given to) the scheme that needs (or ignores) it.
        """
        section = cfg.get("sampling", {"scheme": "seeded"})
        if not isinstance(section, dict):
            raise ValueError(f"sampling: expected a section of keys, got {section!r}")
        if unknown := set(section) - SAMPLING_KEYS:
            raise ValueError(f"sampling: unknown key(s) {sorted(unknown)}")
        scheme = section.get("scheme")
        if scheme not in SAMPLING_SCHEMES:
            raise ValueError(
                f"sampling: scheme {scheme!r} is not one of "
                f"{', '.join(SAMPLING_SCHEMES)}"
            )
        population = section.get("population")
        if (scheme == "global_seed") != (population is not None):
            raise ValueError(
                "sampling: the global_seed scheme needs a population, and only it"
            )
        return cls(scheme, None if population is None else int(population))


def sample_ensemble(
    field: InterpolatedBoozerField,
    nparticles: int,
    cfg: "BenchmarkConfig",
    velocity: float,
    comm: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """A benchmark's ensemble of nparticles, sampled as its config says.

    Parameters
    ----------
    field : InterpolatedBoozerField
        The equilibrium positions are sampled in.
    nparticles : int
        Ensemble size.
    cfg : BenchmarkConfig
        The benchmark's config (its seed and sampling).
    velocity : float
        Speed [m/s]; parallel speeds are uniform in [-velocity, velocity].
    comm : MPI communicator or None
        For the seeded scheme, which samples on rank 0 and broadcasts. The
        global_seed scheme draws on every rank alike, needing no
        communication, as the numpy global generator is seeded per process.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (nparticles, 3) Boozer positions and (nparticles,) parallel speeds.

    Raises
    ------
    ValueError
        If the ensemble is larger than the global_seed population.
    """
    sampling, seed = cfg.sampling, cfg.seed
    if sampling.scheme == "seeded":
        return sample_particles(field, nparticles, seed, velocity, comm=comm)
    population = sampling.population
    if population is None or nparticles > population:
        raise ValueError(f"{nparticles} particles from a population of {population}")
    points, vpar = global_seed_population(field, population, seed, velocity)
    # copies: a tracer may modify its inputs, which would alter the population
    return points[:nparticles].copy(), vpar[:nparticles].copy()


# the last population drawn, as (field, (population, seed, velocity), arrays):
# a leg samples one population for every ensemble, and each draw costs
# seconds; the field is held so that its identity cannot be reused
_last_population: tuple[Any, tuple, tuple[np.ndarray, np.ndarray]] | None = None


def global_seed_population(
    field: InterpolatedBoozerField, population: int, seed: int, velocity: float
) -> tuple[np.ndarray, np.ndarray]:
    """The global_seed scheme's population, drawn once per process.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (population, 3) positions and (population,) parallel speeds, as
        upstream's examples draw them from numpy's global generator.
    """
    global _last_population
    key = (population, seed, velocity)
    if (
        _last_population is not None
        and _last_population[0] is field
        and _last_population[1] == key
    ):
        return _last_population[2]
    np.random.seed(seed)  # the legacy global generator, as the examples use
    points = initialize_position_profile(field, population, reactivity)
    if points is None:  # only a non-root rank given a communicator gets None
        raise RuntimeError(f"sampling {population} positions returned nothing")
    vpar = np.random.uniform(-velocity, velocity, (population,))
    _last_population = (field, key, (points, vpar))
    return points, vpar


PERTURBATION_KEYS = {"ae3d_file", "max_dB_normal_by_B0", "minor_radius_m"}


@dataclass(frozen=True)
class Perturbation:
    """Shear Alfven waves on the equilibrium (a config's ``perturbation``).

    The waves of an AE3D eigenvector, scaled as upstream's SAW examples do.
    """

    ae3d_file: str  # .npy eigenvector, relative to the benchmarks directory
    # peak normal field perturbation over B0 (config key max_dB_normal_by_B0, as
    # upstream names it), dimensionless
    max_db_normal_by_b0: float
    minor_radius_m: float  # minor radius the eigenvector is scaled by [m]

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "Perturbation | None":
        """The config's waves, or None for an unperturbed benchmark.

        Raises
        ------
        ValueError
            If the section's keys are not exactly PERTURBATION_KEYS.
        """
        section = cfg.get("perturbation")
        if section is None:
            return None
        if set(section) != PERTURBATION_KEYS:
            raise ValueError(
                f"perturbation: needs exactly {sorted(PERTURBATION_KEYS)}, "
                f"got {sorted(section)}"
            )
        return cls(
            ae3d_file=str(section["ae3d_file"]),
            max_db_normal_by_b0=float(section["max_dB_normal_by_B0"]),
            minor_radius_m=float(section["minor_radius_m"]),
        )


def build_waves(
    cfg: "BenchmarkConfig", field: InterpolatedBoozerField
) -> ShearAlfvenWavesSuperposition | None:
    """The config's waves on the interpolated equilibrium, or None.

    The caller must keep ``field`` alive as long as the waves: they return
    it (with its field type) only while its Python object exists.
    """
    perturbation = cfg.perturbation
    if perturbation is None:
        return None
    return ShearAlfvenWavesSuperposition.from_ae3d(
        eigenvector=AE3DEigenvector.load_from_numpy(
            filename=input_path(perturbation.ae3d_file)
        ),
        B0=field,
        max_dB_normal_by_B0=perturbation.max_db_normal_by_b0,
        minor_radius_meters=perturbation.minor_radius_m,
    )


# the CPU perturbed tracer's equations per equilibrium type; the GPU has wave
# kernels for these two only
PERTURBED_MODES = {"vac": "gc_vac", "nok": "gc_noK"}


def perturbed_mode(field_type: str) -> str:
    """The CPU perturbed tracer's mode for an equilibrium's field type.

    Raises
    ------
    ValueError
        For a field type without a wave kernel (finite beta with K).
    """
    if field_type not in PERTURBED_MODES:
        raise ValueError(
            f"waves on a {field_type!r} equilibrium: the GPU traces them on a "
            "vacuum or no-K one only (enforce_vacuum, or no_K)"
        )
    return PERTURBED_MODES[field_type]


def magnetic_moments(
    field: InterpolatedBoozerField,
    points: np.ndarray,
    vpar: np.ndarray,
    velocity: float,
) -> np.ndarray:
    """Each particle's magnetic moment at its start, from the speed [m/s].

    mu = (v^2 - vpar^2) / (2 |B|), per unit mass, as upstream's SAW examples
    compute it; the waves conserve it while they change the energy.

    Returns
    -------
    np.ndarray
        (nparticles,) magnetic moments [m^2 s^-2 T^-1].
    """
    field.set_points(np.ascontiguousarray(points))
    return (velocity**2 - vpar**2) / (2.0 * field.modB()[:, 0])


BACKGROUND_KEYS = {"density_m3", "temperature_eV", "grid_points", "species"}
SPECIES_KEYS = {"name", "mass_kg", "charge_C", "density_fraction"}
# exponent of the density profile 1 - s^DENSITY_PROFILE_EXPONENT, that of the birth
# distribution (reactivity) and of upstream's collisional example
DENSITY_PROFILE_EXPONENT = 5


@dataclass(frozen=True)
class Species:
    """One thermal background species (an entry of ``backgrounds.species``)."""

    name: str
    mass: float  # [kg]
    charge: float  # signed [C]
    density_fraction: float  # of the electron density, dimensionless


@dataclass(frozen=True)
class Backgrounds:
    """The thermal plasma a collisional benchmark's particles collide with.

    Every species shares the profiles of the birth distribution (reactivity),
    as upstream's collisional example: density
    ``density_fraction * density_m3 * (1 - s^5)`` and temperature
    ``temperature_eV * (1 - s)``.
    """

    density: float  # electron density on axis [m^-3]
    temperature: float  # temperature on axis [eV]
    grid_points: int  # uniform s points the profiles are tabulated on
    species: tuple[Species, ...]

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "Backgrounds":
        """The config's ``backgrounds`` section.

        Raises
        ------
        ValueError
            If the section is missing, its keys or any species' keys are not
            exactly those expected, or it lists no species.
        """
        section = cfg.get("backgrounds")
        if section is None:
            raise ValueError("a collisional benchmark needs a backgrounds section")
        if set(section) != BACKGROUND_KEYS:
            raise ValueError(
                f"backgrounds: needs exactly {sorted(BACKGROUND_KEYS)}, "
                f"got {sorted(section)}"
            )
        if not section["species"]:
            raise ValueError("backgrounds: no species")
        species = []
        for entry in section["species"]:
            if set(entry) != SPECIES_KEYS:
                raise ValueError(
                    f"backgrounds.species: needs exactly {sorted(SPECIES_KEYS)}, "
                    f"got {sorted(entry)}"
                )
            species.append(
                Species(
                    name=str(entry["name"]),
                    mass=float(entry["mass_kg"]),
                    charge=float(entry["charge_C"]),
                    density_fraction=float(entry["density_fraction"]),
                )
            )
        return cls(
            density=float(section["density_m3"]),
            temperature=float(section["temperature_eV"]),
            grid_points=int(section["grid_points"]),
            species=tuple(species),
        )

    def thermal_backgrounds(self) -> list[ThermalBackground]:
        """The species as firm3d's ThermalBackground, for either tracer."""

        def temperature(s: float) -> float:
            return self.temperature * (1.0 - s)

        def density(fraction: float) -> Any:
            return lambda s: (
                fraction * self.density * (1.0 - s**DENSITY_PROFILE_EXPONENT)
            )

        return [
            ThermalBackground(
                n_profile=density(sp.density_fraction),
                T_profile=temperature,
                mass=sp.mass,
                charge=sp.charge,
                n_grid_points=self.grid_points,
            )
            for sp in self.species
        ]


def check_sections(cfg: dict[str, Any]) -> None:
    """Fail unless each of the kind's plain sections has exactly its keys.

    Each kind's sections are in kinds.KINDS; checking them before any leg
    runs makes a misspelt or missing key fail at load, not mid-run.

    Raises
    ------
    ValueError
        On an unknown kind, or a section missing, empty, or with missing or
        unknown keys.
    """
    for name, keys in kinds.kind(cfg).sections.items():
        section = cfg.get(name)
        if not isinstance(section, dict) or set(section) != keys:
            found = sorted(section) if isinstance(section, dict) else section
            raise ValueError(
                f"a {kinds.kind_of(cfg)} config's {name} section needs exactly "
                f"the keys {sorted(keys)}, got {found!r}"
            )


def validate_workload(cfg: dict[str, Any]) -> None:
    """Fail on a config's workload options before any leg runs.

    Raises
    ------
    ValueError
        On a plain section without exactly its kind's keys (check_sections),
        an unknown GPU table source, sampling, perturbation, or backgrounds
        section, a tolerance that is not positive and finite, a tolerance
        mapping without exactly one entry per leg, no_K without
        enforce_vacuum: false, waves with a GPU table not taken from the
        interpolated field (the waves' equilibrium), or a collisional
        benchmark without backgrounds.
    """
    check_sections(cfg)
    gpu_table_from(cfg)
    Sampling.from_config(cfg)
    if "tol" in cfg["tracing"]:
        for backend in TOL_BACKENDS:
            tracing_tol(cfg, backend)
    if kinds.kind(cfg).needs_backgrounds or "backgrounds" in cfg:
        Backgrounds.from_config(cfg)
    if no_k(cfg) and enforce_vacuum(cfg):
        raise ValueError("no_K: true needs enforce_vacuum: false")
    if Perturbation.from_config(cfg) is not None:
        if gpu_table_from(cfg) != "interpolated_field":
            raise ValueError(
                "with waves the GPU tabulates their equilibrium, the "
                "interpolated field: gpu_table_from must be interpolated_field"
            )
        if not (enforce_vacuum(cfg) or no_k(cfg)):
            raise ValueError(
                "waves need a vacuum (enforce_vacuum) or no-K (no_K) equilibrium"
            )


TOL_BACKENDS = ("cpu", "metal")  # the legs a tracing.tol mapping names


def tracing_tol(cfg: dict[str, Any], backend: str) -> float:
    """The ODE tolerance (abstol = reltol) a leg traces with.

    tracing.tol is one number for both legs, or a mapping by leg
    ({cpu: ..., metal: ...}) for a workload that runs each tracer at its own
    tolerance, such as the loosest at which each conserves energy.

    Parameters
    ----------
    cfg : dict[str, Any]
        Benchmark config.
    backend : str
        The leg, one of TOL_BACKENDS.

    Returns
    -------
    float
        The tolerance, dimensionless.

    Raises
    ------
    ValueError
        If the backend is unknown, a mapping does not name exactly the legs
        in TOL_BACKENDS, or the tolerance is not a positive finite number.
    """
    if backend not in TOL_BACKENDS:
        raise ValueError(f"unknown leg {backend!r}: expected one of {TOL_BACKENDS}")
    tol = cfg["tracing"]["tol"]
    where = "tracing.tol"
    if isinstance(tol, dict):
        if set(tol) != set(TOL_BACKENDS):
            raise ValueError(
                f"tracing.tol by leg names {sorted(tol)}: "
                f"expected exactly {sorted(TOL_BACKENDS)}"
            )
        tol, where = tol[backend], f"tracing.tol.{backend}"
    # bool is an int to Python; YAML reads a forgotten value as None
    if (
        isinstance(tol, bool)
        or not isinstance(tol, int | float)
        or not 0 < tol < math.inf
    ):
        raise ValueError(f"{where} must be a positive finite number, got {tol!r}")
    return float(tol)


def sample_particles(
    field: InterpolatedBoozerField,
    nparticles: int,
    seed: int,
    velocity: float,
    comm: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample fusion-birth positions and uniform parallel velocities.

    Parallel speeds are uniform in [-velocity, velocity] [m/s].

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (nparticles, 3) Boozer positions and (nparticles,) parallel speeds,
        both float64. Deterministic in (field, nparticles, seed).
    """
    points = initialize_position_profile(
        field, nparticles, reactivity, comm=comm, seed=seed
    )
    vpar = initialize_velocity_uniform(velocity, nparticles, comm=comm, seed=seed)
    # both broadcast from rank 0, so every rank holds the markers
    if points is None or vpar is None:
        raise RuntimeError(f"sampling {nparticles} markers returned nothing")
    return points, vpar


def lost_mask(final_times: np.ndarray, tmax: float) -> np.ndarray:
    """Which particles were lost: their trace ended before tmax.

    Parameters
    ----------
    final_times : np.ndarray
        (nparticles,) final time of each trace [s].
    tmax : float
        Requested tracing time [s].

    Returns
    -------
    np.ndarray
        (nparticles,) bool, True where the particle was lost.
    """
    return final_times < tmax * (1.0 - TMAX_REL_TOL)


def n_lost(res_tys: list[np.ndarray], tmax: float) -> int:
    """Number of particles whose trace ended before tmax (after snapping)."""
    return int(np.sum(lost_mask(np.array([ty[-1, 0] for ty in res_tys]), tmax)))


def save_options(cfg: "BenchmarkConfig") -> dict[str, Any]:
    """The tracers' trajectory-saving arguments.

    A trajectories benchmark's tracing section sets dt_save_s: the tracers
    then record every particle's state every dt_save_s [s], as upstream's
    trajectory examples do, and the legs time that. Otherwise they keep
    only each trace's start and end.
    """
    dt_save = cfg.tracing.dt_save_s
    if dt_save is None:
        return {"forget_exact_path": True}
    return {"forget_exact_path": False, "dt_save": dt_save}


# (points, vpar, tmax) -> per-particle trajectories, column 0 time [s]
LossTracer = Callable[[np.ndarray, np.ndarray, float], list[np.ndarray]]
# nparticles -> the benchmark's first nparticles: (n, 3) positions, (n,) vpar
Sampler = Callable[[int], tuple[np.ndarray, np.ndarray]]


def stopwatch_job(verbose: bool) -> set[int] | None:
    """The benchmark's own processes, for its legs' Stopwatches: on the rank
    that files the results (``verbose``), None on the others, which only
    time. Collective over the MPI ranks."""
    job = mach.job_pids(comm_world)
    return job if verbose else None


def repeats(backend: str, nparticles: int) -> int:
    """How many times a leg of backend ("cpu" or "metal") times an ensemble
    of nparticles (TIMING_REPEATS)."""
    if backend == "metal" or nparticles <= CPU_REPEAT_MAX_PARTICLES:
        return TIMING_REPEATS
    return 1


def time_in_rounds(
    labels: list[str],
    counts: list[int],
    trace: Callable[[int], Any],
    record: Callable[[int, Any], dict[str, Any]],
    verbose: bool,
) -> list[dict[str, Any]]:
    """Time trace(i) counts[i] times for each workload i, in rounds.

    Each round times every workload with repeats left, in order, so that a
    drift in the Mac's speed over the leg (heat, other work) reaches each
    workload alike rather than whichever was timed last. Only a workload's
    first result is kept: record(i, result) turns it into the workload's
    fields, outside the timing; the repeats' results are dropped.

    Parameters
    ----------
    labels : list[str]
        Each workload's name in the progress printed (``verbose``).
    counts : list[int]
        How many times to time each workload (repeats).
    trace : Callable[[int], Any]
        Traces workload i, leaving everything it reads unchanged.
    record : Callable[[int, Any], dict[str, Any]]
        Workload i's fields from its first result.
    verbose : bool
        Print progress (rank 0 of an MPI leg), which also files the
        timings' conditions (stopwatch_job).

    Returns
    -------
    list[dict[str, Any]]
        Each workload's fields, with its timing fields (timed_fields).
        Collective over the MPI ranks.
    """
    job = stopwatch_job(verbose)
    fields: list[dict[str, Any]] = [{} for _ in counts]
    timings: list[list[dict[str, Any]]] = [[] for _ in counts]
    for round_ in range(max(counts, default=0)):
        for i, count in enumerate(counts):
            if round_ >= count:
                continue
            if comm_world is not None:  # rank 0's record must not be timed
                comm_world.Barrier()
            with mach.Stopwatch(job) as clock:
                result = trace(i)
            timings[i].append(clock.timing)
            if verbose:
                print(
                    f"{labels[i]}: {clock.wall_s:.2f} s wall "
                    f"(timing {round_ + 1} of {count})",
                    flush=True,
                )
            if round_ == 0:
                fields[i] = record(i, result)
            del result  # never hold a repeat's traces beside the next
    return [{**f, **timed_fields(t)} for f, t in zip(fields, timings, strict=True)]


def timed_fields(timings: list[dict[str, Any]]) -> dict[str, Any]:
    """A workload's timing fields from its Stopwatch timings: the one, or the
    median wall time with every timing, conditions and all, under
    ``repeats``."""
    if len(timings) == 1:
        return timings[0]
    return {
        "wall_s": statistics.median(t["wall_s"] for t in timings),
        "repeats": timings,
    }


def trace_workloads(
    cfg: "BenchmarkConfig",
    trace: Callable[[np.ndarray, np.ndarray, float], Any],
    sample: Sampler,
    backend: str,
    verbose: bool,
    record: Callable[[Any, int, float, bool], dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Time a benchmark's scaling ensembles and its validation ensemble, in
    rounds (time_in_rounds, repeats).

    Every trace gets fresh copies of its ensemble, as a tracer may modify
    its inputs. record(result, nparticles, tmax, validation) gives an
    ensemble's fields from its first trace.

    Returns
    -------
    tuple[list[dict[str, Any]], dict[str, Any]]
        The scaling ensembles' entries and the validation ensemble's, each
        with ``nparticles``, ``tmax_s`` and its timing fields.
    """
    tmax = cfg.tracing.tmax_s
    val = cfg.ensemble()
    workloads = [(n, tmax) for n in cfg.scaling_nparticles]
    workloads.append((val.nparticles, val.tmax_s))
    ensembles = [sample(n) for n, _ in workloads]
    last = len(workloads) - 1
    labels = [f"n={n}" for n, _ in workloads[:last]]
    labels.append(f"validation n={workloads[last][0]}, tmax={workloads[last][1]:g}")

    def trace_one(i: int) -> Any:
        points, vpar = ensembles[i]
        return trace(points.copy(), vpar.copy(), workloads[i][1])

    def record_one(i: int, result: Any) -> dict[str, Any]:
        n, t = workloads[i]
        return {"nparticles": n, "tmax_s": t, **record(result, n, t, i == last)}

    entries = time_in_rounds(
        labels,
        [repeats(backend, n) for n, _ in workloads],
        trace_one,
        record_one,
        verbose,
    )
    return entries[:last], entries[last]


def run_loss_workloads(
    cfg: "BenchmarkConfig",
    trace: LossTracer,
    sample: Sampler,
    backend: str,
    results: dict[str, Any],
    verbose: bool,
) -> np.ndarray:
    """Trace a loss benchmark's scaling and validation ensembles.

    Both loss legs trace the same ensembles in the same order
    (trace_workloads): the scaling ensembles, timed, then the validation
    ensemble, whose loss-fraction curve and final states are filed, and
    then the repeats. Only the tracer differs between the legs.

    Parameters
    ----------
    cfg : BenchmarkConfig
        The benchmark's config.
    trace : LossTracer
        The leg's tracer.
    sample : Sampler
        The benchmark's ensembles.
    backend : str
        The leg's backend, "cpu" or "metal", which sets the repeats.
    results : dict[str, Any]
        Gains ``scaling`` (wall time and losses per ensemble) and
        ``validation`` (wall time, losses, and the loss-fraction curve).
    verbose : bool
        Print progress (rank 0 of an MPI leg).

    Returns
    -------
    np.ndarray
        (nparticles, ncols) final rows of the validation ensemble's
        trajectories, survivors' times snapped onto tmax.
    """
    final: list[np.ndarray] = []

    def record(
        res_tys: list[np.ndarray], n: int, tmax: float, validation: bool
    ) -> dict[str, Any]:
        snap_survivor_times_inplace(res_tys, tmax)
        fields: dict[str, Any] = {"n_lost": n_lost(res_tys, tmax)}
        if verbose:
            name = f"validation n={n}" if validation else f"n={n}"
            print(f"{name}: {fields['n_lost']} lost", flush=True)
        if not validation:
            return fields
        times, loss_frac = compute_loss_fraction(
            res_tys, tmin=cfg.ensemble().tmin_s, tmax=tmax
        )
        fields.update(loss_times_s=times.tolist(), loss_fraction=loss_frac.tolist())
        if not save_options(cfg)["forget_exact_path"]:  # trajectories were saved
            fields["saved_rows"] = int(sum(len(ty) for ty in res_tys))
        final.append(np.array([ty[-1, :] for ty in res_tys]))
        if verbose:
            print(f"final loss fraction {loss_frac[-1]:.4f}", flush=True)
        return fields

    results["scaling"], results["validation"] = trace_workloads(
        cfg, trace, sample, backend, verbose, record
    )
    return final[0]


def final_states_path(results_path: Path) -> Path:
    """Where the final states belonging to a results JSON are stored."""
    return results_path.with_name(f"{results_path.stem}_final_states.npz")


def write_results(
    path: Path, results: dict[str, Any], final_states: np.ndarray
) -> None:
    """Write benchmark results as JSON, and the final states beside them.

    The final states go to a compressed .npz (see final_states_path) rather
    than into the JSON: as text they would triple the size of every run
    committed to the repository.

    Parameters
    ----------
    path : Path
        JSON file to write.
    results : dict[str, Any]
        Timings, loss counts, and loss-fraction curves.
    final_states : np.ndarray
        (nparticles, 5) float64 final (t, s, theta, zeta, vpar) of the
        validation ensemble; collisional benchmarks append the speed v.
    """
    write_json(path, results)
    np.savez_compressed(final_states_path(path), final_states=final_states)


def write_json(path: Path, results: dict[str, Any]) -> None:
    """Write a leg's results as indented JSON, ending in a newline."""
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")  # the repo's end-of-file-fixer hook would rewrite it
