"""Benchmark configs, loaded into typed structures at the boundary.

A benchmark's config.yaml is parsed once, by load (or, for a config already
parsed, such as the one a run filed in its run.json, by parse), into a
BenchmarkConfig: every key of the file is checked against what its kind
reads, so a misspelt or missing key fails when the config is loaded, not as
a KeyError deep in a leg or a plot. The sections that already had their own
typed loaders (particle, coils, backgrounds, sampling, perturbation) are
parsed by them, with their checks.

The parsed mapping itself is kept, as ``raw``: run fingerprints are hashes
of it (tooling/fingerprints.py) and runs file it, so both stay exactly what
they were before configs were typed, and every filed run stays current.
Nothing else reads it: the legs, and the helpers they share, take the
BenchmarkConfig.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from tooling import common as bc
from tooling import kinds
from tooling.cartesian import Coils

# top-level keys every kind may have, and those every kind must
COMMON_KEYS = frozenset(
    {"kind", "description", "glance_title", "execution", "particle", "seed"}
)
COMMON_REQUIRED = frozenset({"description", "particle", "seed"})
# the fusion-birth kinds' keys (loss, collisions, Cartesian, trajectories)
ALPHA_KEYS = frozenset(
    {"tracing", "validation", "interpolation", "scaling_nparticles", "sampling"}
)
ALPHA_REQUIRED = ALPHA_KEYS - {"sampling"}
# the keys of a field built from an equilibrium (tooling.common.build_field)
EQUILIBRIUM_KEYS = frozenset(
    {"boozmn_file", "enforce_vacuum", "no_K", "gpu_table_from"}
)
CONSERVATION_KEYS = frozenset(
    {
        "boozmn_file",
        "helicity",
        "interpolation",
        "tracing",
        "nparticles",
        "resolutions",
        "tolerances",
    }
)
# each kind's top-level keys beyond COMMON_KEYS: (allowed, required)
KIND_KEYS = {
    "loss": (
        ALPHA_KEYS | EQUILIBRIUM_KEYS | {"perturbation"},
        ALPHA_REQUIRED | {"boozmn_file"},
    ),
    "trajectories": (ALPHA_KEYS | EQUILIBRIUM_KEYS, ALPHA_REQUIRED | {"boozmn_file"}),
    "collisions": (
        ALPHA_KEYS | EQUILIBRIUM_KEYS | {"backgrounds"},
        ALPHA_REQUIRED | {"boozmn_file", "backgrounds"},
    ),
    "cartesian": (ALPHA_KEYS | {"coils"}, ALPHA_REQUIRED | {"coils"}),
    "cartesian_trajectories": (ALPHA_KEYS | {"coils"}, ALPHA_REQUIRED | {"coils"}),
    "cartesian_collisions": (
        ALPHA_KEYS | EQUILIBRIUM_KEYS | {"coils", "backgrounds"},
        ALPHA_REQUIRED | {"boozmn_file", "coils", "backgrounds"},
    ),
    "conservation": (CONSERVATION_KEYS, CONSERVATION_KEYS),
}
HELICITY_KEYS = frozenset({"m", "n"})
EXECUTION_KEYS = frozenset({"cpu_rank_memory_gb"})

T = TypeVar("T")


@dataclass(frozen=True)
class Tracing:
    """A config's ``tracing`` section."""

    tmax_s: float  # physical tracing time per marker [s]
    tol_cpu: float | None  # ODE tolerance of the CPU leg (None: conservation)
    tol_metal: float | None  # and of the Metal leg
    dt_save_s: float | None  # trajectory save interval [s], if saved
    rng_seed: int | None  # base seed of the collision kicks, collisional kinds

    def tol(self, backend: str) -> float:
        """The tolerance a leg ("cpu" or "metal") traces with.

        Raises
        ------
        ValueError
            If the backend is unknown or the config sets no tolerance.
        """
        tol = {"cpu": self.tol_cpu, "metal": self.tol_metal}.get(backend)
        if tol is None:
            raise ValueError(f"no tracing tolerance for leg {backend!r}")
        return tol

    def collision_seed(self) -> int:
        """The base seed of the collision kicks (rng_seed).

        Raises
        ------
        ValueError
            If the tracing section has none: a collisionless kind.
        """
        return given(self.rng_seed, "tracing.rng_seed")


@dataclass(frozen=True)
class Validation:
    """A config's ``validation`` section: the ensemble whose physics is compared."""

    nparticles: int
    tmax_s: float  # physical tracing time [s]
    tmin_s: float  # start of the loss-fraction curve [s]


@dataclass(frozen=True)
class Interpolation:
    """A config's ``interpolation`` section."""

    degree: int  # degree of the interpolant, dimensionless
    resolution: int | None  # table resolution (None: conservation sweeps it)


@dataclass(frozen=True)
class Conservation:
    """A conservation config's sweep: the ensemble, and the grid it is traced on."""

    helicity_m: int  # poloidal helicity of the quasi-symmetric field
    helicity_n: int  # toroidal helicity
    nparticles: int
    resolutions: tuple[int, ...]  # table resolutions swept, dimensionless
    tolerances: tuple[float, ...]  # ODE tolerances swept, dimensionless
    dt_save_s: float  # interval p_eta is checked at [s]


@dataclass(frozen=True)
class BenchmarkConfig:
    """A benchmark config, checked and typed; ``raw`` is it as parsed."""

    raw: dict[str, Any]  # what fingerprints hash and runs file: never edited
    kind: str
    description: str  # plot subtitle
    glance_title: str | None  # names the benchmark's rows at a glance
    particle: bc.Particle
    seed: int
    tracing: Tracing
    interpolation: Interpolation
    cpu_rank_memory_gb: float | None  # execution: peak memory per MPI rank [GB]
    # the fusion-birth kinds'
    validation: Validation | None
    scaling_nparticles: tuple[int, ...]
    sampling: bc.Sampling
    # a field from an equilibrium
    boozmn_file: str | None
    enforce_vacuum: bool
    no_k: bool
    gpu_table_from: str
    perturbation: bc.Perturbation | None
    # a coil field, and collisions
    coils: Coils | None
    backgrounds: bc.Backgrounds | None
    # the conservation kind's
    conservation: Conservation | None

    def ensemble(self) -> Validation:
        """The validation ensemble of a fusion-birth kind.

        Raises
        ------
        ValueError
            For a kind without one (conservation).
        """
        if self.validation is None:
            raise ValueError(f"a {self.kind} config has no validation ensemble")
        return self.validation

    def sweep(self) -> Conservation:
        """The conservation kind's sweep.

        Raises
        ------
        ValueError
            For any other kind.
        """
        if self.conservation is None:
            raise ValueError(f"a {self.kind} config has no conservation sweep")
        return self.conservation

    def resolution(self) -> int:
        """The interpolation resolution of a kind that fixes one.

        Raises
        ------
        ValueError
            For conservation, which sweeps it.
        """
        return given(
            self.interpolation.resolution, f"a {self.kind} config's resolution"
        )

    def equilibrium_file(self) -> str:
        """The equilibrium (boozmn or VMEC wout file) of a kind that has one.

        Raises
        ------
        ValueError
            For a coil-field kind without one (cartesian).
        """
        return given(self.boozmn_file, f"a {self.kind} config's boozmn_file")

    def coil_set(self) -> Coils:
        """The coils of a coil-field kind.

        Raises
        ------
        ValueError
            For a kind without them.
        """
        return given(self.coils, f"a {self.kind} config's coils")

    def thermal_plasma(self) -> bc.Backgrounds:
        """The backgrounds of a collisional kind.

        Raises
        ------
        ValueError
            For a collisionless kind.
        """
        return given(self.backgrounds, f"a {self.kind} config's backgrounds")

    def title(self, default: str) -> str:
        """The benchmark's at-a-glance title: glance_title, or the kind's
        default for configs written before the key existed."""
        return default if self.glance_title is None else self.glance_title


def given(value: T | None, what: str) -> T:
    """value, which a kind that reads it always has.

    Raises
    ------
    ValueError
        If it is None: the config's kind has no such key.
    """
    if value is None:
        raise ValueError(f"{what} is not set")
    return value


def load(path: Path) -> BenchmarkConfig:
    """Load and check a benchmark's config.yaml.

    Raises
    ------
    ValueError
        As parse.
    """
    return parse(bc.load_config(path))


def parse(raw: dict[str, Any]) -> BenchmarkConfig:
    """Check a parsed config and type it.

    Parameters
    ----------
    raw : dict[str, Any]
        The config as YAML parses it.

    Returns
    -------
    BenchmarkConfig
        Typed, with ``raw`` the mapping given (not copied: it is not edited).

    Raises
    ------
    ValueError
        On an unknown kind, a top-level key the kind does not read or a
        required one missing, an execution or helicity section without
        exactly its keys, and whatever tooling.common.validate_workload
        and the sections' own loaders reject.
    """
    kind = kinds.kind_of(raw)
    kinds.kind(raw)  # an unknown kind fails here
    check_top_level(raw, kind)
    bc.validate_workload(raw)
    tracing = raw["tracing"]
    has_tol = "tol" in tracing
    execution = check_keys(raw.get("execution", {}), EXECUTION_KEYS, "execution")
    memory = execution.get("cpu_rank_memory_gb")
    validation = raw.get("validation")
    return BenchmarkConfig(
        raw=raw,
        kind=kind,
        description=str(raw["description"]),
        glance_title=None if "glance_title" not in raw else str(raw["glance_title"]),
        particle=bc.particle(raw),
        seed=int(raw["seed"]),
        tracing=Tracing(
            tmax_s=float(tracing["tmax_s"]),
            tol_cpu=bc.tracing_tol(raw, "cpu") if has_tol else None,
            tol_metal=bc.tracing_tol(raw, "metal") if has_tol else None,
            dt_save_s=None
            if "dt_save_s" not in tracing
            else float(tracing["dt_save_s"]),
            rng_seed=None if "rng_seed" not in tracing else int(tracing["rng_seed"]),
        ),
        interpolation=Interpolation(
            degree=int(raw["interpolation"]["degree"]),
            resolution=(
                int(raw["interpolation"]["resolution"])
                if "resolution" in raw["interpolation"]
                else None
            ),
        ),
        cpu_rank_memory_gb=None if memory is None else float(memory),
        validation=None
        if validation is None
        else Validation(
            nparticles=int(validation["nparticles"]),
            tmax_s=float(validation["tmax_s"]),
            tmin_s=float(validation["tmin_s"]),
        ),
        scaling_nparticles=tuple(int(n) for n in raw.get("scaling_nparticles", ())),
        sampling=bc.Sampling.from_config(raw),
        boozmn_file=None if "boozmn_file" not in raw else str(raw["boozmn_file"]),
        enforce_vacuum=bc.enforce_vacuum(raw),
        no_k=bc.no_k(raw),
        gpu_table_from=bc.gpu_table_from(raw),
        perturbation=bc.Perturbation.from_config(raw),
        coils=Coils.from_config(raw) if "coils" in raw else None,
        backgrounds=bc.Backgrounds.from_config(raw) if "backgrounds" in raw else None,
        conservation=conservation(raw) if kind == "conservation" else None,
    )


def check_top_level(raw: dict[str, Any], kind: str) -> None:
    """Fail unless the config's top-level keys are among its kind's, and
    hold the required ones and the kind's plain sections.

    Raises
    ------
    ValueError
        Naming the unknown or missing keys.
    """
    allowed, required = KIND_KEYS[kind]
    allowed |= COMMON_KEYS
    if unknown := set(raw) - allowed:
        raise ValueError(
            f"a {kind} config has no key(s) {sorted(unknown)}; "
            f"its keys are {sorted(allowed)}"
        )
    if missing := (required | COMMON_REQUIRED) - set(raw):
        raise ValueError(f"a {kind} config needs the key(s) {sorted(missing)}")


def check_keys(section: Any, keys: frozenset[str], name: str) -> dict[str, Any]:
    """A section that may hold only ``keys``, returned as given.

    Raises
    ------
    ValueError
        If it is not a mapping, or holds another key.
    """
    if not isinstance(section, dict) or not set(section) <= keys:
        found = sorted(section) if isinstance(section, dict) else section
        raise ValueError(f"{name} may hold only {sorted(keys)}, got {found!r}")
    return section


def conservation(raw: dict[str, Any]) -> Conservation:
    """A conservation config's sweep.

    Raises
    ------
    ValueError
        If the helicity section does not have exactly the keys m and n.
    """
    helicity = check_keys(raw.get("helicity"), HELICITY_KEYS, "helicity")
    if set(helicity) != HELICITY_KEYS:
        raise ValueError(f"helicity needs exactly m and n, got {sorted(helicity)}")
    return Conservation(
        helicity_m=int(helicity["m"]),
        helicity_n=int(helicity["n"]),
        nparticles=int(raw["nparticles"]),
        resolutions=tuple(int(r) for r in raw["resolutions"]),
        tolerances=tuple(float(t) for t in raw["tolerances"]),
        dt_save_s=float(raw["tracing"]["dt_save_s"]),
    )
