"""Shared pieces of the CPU and Metal scaling benchmarks.

Field setup and fusion-birth sampling, identical between the two scripts so
that both tracers integrate the same markers in the same field.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from ruamel.yaml import YAML

from firm3d.field.boozermagneticfield import (
    BoozerRadialInterpolant,
    InterpolatedBoozerField,
)
from firm3d.field.tracing_helpers import (
    initialize_position_profile,
    initialize_velocity_uniform,
)
from firm3d.util.functions import sigmav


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
        the pinning do; their benchmarks were superseded by a ``-v2`` name.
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
        if ty[-1, 0] >= tmax * (1.0 - TMAX_REL_TOL):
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


def build_field(
    cfg: dict[str, Any], comm: Any = None
) -> tuple[BoozerRadialInterpolant, InterpolatedBoozerField]:
    """Build the interpolated equilibrium both tracers share.

    The vacuum field is enforced unless the config says otherwise
    (enforce_vacuum), so that the CPU and GPU tracers integrate the same
    equations.

    Parameters
    ----------
    cfg : dict[str, Any]
        Parsed benchmark config.
    comm : MPI communicator or None
        Passed through to the field build.

    Returns
    -------
    tuple[BoozerRadialInterpolant, InterpolatedBoozerField]
        The radial interpolant (which must stay alive) and the tabulated
        equilibrium at the configured resolution.
    """
    interp = cfg["interpolation"]
    res = int(interp["resolution"])
    bri = BoozerRadialInterpolant(
        cfg["boozmn_file"],
        int(interp["degree"]),
        enforce_vacuum=enforce_vacuum(cfg),
        comm=comm,
    )
    # comm goes to the radial interpolant only, as in the upstream examples:
    # it parallelises over Fourier modes, so every rank's internal Allreduce
    # has the same buffer size. Passing comm here as well splits the grid
    # points across ranks, and the nested mode-sum Allreduces then disagree
    # in size between ranks (MPI_ERR_TRUNCATE / deadlock).
    field = InterpolatedBoozerField(
        bri,
        int(interp["degree"]),
        ns_interp=res,
        ntheta_interp=res,
        nzeta_interp=res,
    )
    return bri, field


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

    def reactivity(s: np.ndarray) -> np.ndarray:
        n_d = 1.0 - s**5
        temperature_kev = 11.5 * (1.0 - s)
        return n_d * n_d * sigmav(temperature_kev)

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
        validation ensemble.
    """
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")  # the repo's end-of-file-fixer hook would rewrite it
    np.savez_compressed(final_states_path(path), final_states=final_states)
