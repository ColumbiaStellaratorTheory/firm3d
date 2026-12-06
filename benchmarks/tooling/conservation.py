"""Shared pieces of the CPU and Metal conservation benchmarks.

In a field whose strength is exactly quasi-symmetric with helicity (M, N),
the guiding-centre equations conserve the canonical momentum p_eta, so any
change of p_eta along a trace is numerical error: of the field's
representation on a grid (resolution), of the integrator (tolerance), and of
the arithmetic (float64 or float32). Both legs build the same exactly
quasi-symmetric field, trace the same markers on a grid of resolutions and
tolerances, and measure p_eta on that exact field, so the two backends are
held to one yardstick.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from tooling.common import (
    input_path,
    n_lost,
    repeats,
    time_in_rounds,
    write_json,
)
from tooling.config import BenchmarkConfig
from firm3d.field.boozermagneticfield import BoozerSplineField
from firm3d.field.tracing_helpers import (
    initialize_position_uniform_vol,
    initialize_velocity_uniform,
)
from firm3d.trajectory_helpers import compute_peta

PERCENTILES = (50, 90, 99)  # of the per-marker drift, summarised per cell


def build_spline_field(cfg: BenchmarkConfig, comm: Any = None) -> BoozerSplineField:
    """The exactly quasi-symmetric equilibrium both legs start from.

    Non-symmetric harmonics of B are filtered out, so the field depends on
    (s, M theta - N zeta) only, and K is dropped (field type "nok"), as in
    upstream's examples/resolution_scan. Dropping K matters: with a filtered
    K kept, p_eta drifts by ~1e-5 whatever the resolution, so the drift
    would measure the model rather than the numerics.

    Parameters
    ----------
    cfg : BenchmarkConfig
        The conservation benchmark's config.
    comm : MPI communicator or None
        Parallelises the construction across ranks.

    Returns
    -------
    BoozerSplineField
        The field, of type "nok".
    """
    sweep = cfg.sweep()
    return BoozerSplineField(
        input_path(cfg.equilibrium_file()),
        helicity_M=sweep.helicity_m,
        helicity_N=sweep.helicity_n,
        no_K=True,
        comm=comm,
    )


def sample_particles(
    field: BoozerSplineField,
    nparticles: int,
    seed: int,
    velocity: float,
    comm: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Markers uniform in volume, parallel speeds uniform in pitch.

    Sampled on the exact field, so both legs trace identical markers; parallel
    speeds are uniform in [-velocity, velocity] [m/s].

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (nparticles, 3) Boozer positions and (nparticles,) parallel speeds,
        both float64. Deterministic in (field, nparticles, seed).
    """
    points = initialize_position_uniform_vol(field, nparticles, comm=comm, seed=seed)
    vpar = initialize_velocity_uniform(velocity, nparticles, comm=comm, seed=seed)
    # both broadcast from rank 0, so every rank holds the markers
    if points is None or vpar is None:
        raise RuntimeError(f"sampling {nparticles} markers returned nothing")
    return points, vpar


def peta_scale(field: BoozerSplineField, charge: float) -> float:
    """q |psi_edge|, the natural scale of p_eta, that drifts are measured in.

    ``charge`` is the traced species' charge q [C].

    Raises
    ------
    ValueError
        If the field carries no edge flux.
    """
    if field.psi0 is None:
        raise ValueError("the field has no psi0 (edge toroidal flux / 2 pi)")
    return charge * abs(field.psi0)


def initial_peta(
    field: BoozerSplineField, points: np.ndarray, vpar: np.ndarray, cfg: BenchmarkConfig
) -> np.ndarray:
    """p_eta of the markers' initial states on the exact field.

    Stored with the drifts so that upstream's per-marker relative error,
    drift * peta_scale / |p_eta(0)|, can be recovered.

    Returns
    -------
    np.ndarray
        (nparticles,) float64 p_eta [kg m^2 / s, i.e. J s].
    """
    sweep, species = cfg.sweep(), cfg.particle
    return compute_peta(
        field,
        points,
        vpar,
        species.mass,
        species.charge,
        sweep.helicity_m,
        sweep.helicity_n,
    )


def peta_drift(
    field: BoozerSplineField, res_tys: list[np.ndarray], cfg: BenchmarkConfig
) -> np.ndarray:
    """Largest change of p_eta along each trace, on the exact field.

    Normalised by q |psi_edge|, the natural scale of p_eta itself, rather
    than by each marker's initial p_eta: some markers start with p_eta near
    zero, which would turn an ordinary drift into a huge relative error.

    Parameters
    ----------
    field : BoozerSplineField
        The exact field the traces are measured on.
    res_tys : list[np.ndarray]
        Per marker, the saved states, rows (t, s, theta, zeta, vpar).
    cfg : BenchmarkConfig
        The conservation benchmark's config (for the helicity and the particle).

    Returns
    -------
    np.ndarray
        (nparticles,) float64 drift max_t |p_eta(t) - p_eta(0)| / (q |psi_edge|).
    """
    sweep, species = cfg.sweep(), cfg.particle
    scale = peta_scale(field, species.charge)
    if not res_tys:
        return np.empty(0)
    # every marker's rows in one call (p_eta is pointwise), then per marker
    lengths = np.array([len(ty) for ty in res_tys])
    starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    rows = np.concatenate(res_tys)
    peta = compute_peta(
        field,
        np.ascontiguousarray(rows[:, 1:4]),
        np.ascontiguousarray(rows[:, 4]),
        species.mass,
        species.charge,
        sweep.helicity_m,
        sweep.helicity_n,
    )
    change = np.abs(peta - np.repeat(peta[starts], lengths))
    return np.maximum.reduceat(change, starts) / scale


def time_cells(
    trace: Callable[[float], list[np.ndarray]],
    field: BoozerSplineField,
    cfg: BenchmarkConfig,
    cell: dict[str, Any],
    backend: str,
    verbose: bool,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """One resolution's cells, a cell per tolerance, timed in rounds
    (tooling.common.time_in_rounds).

    Parameters
    ----------
    trace : Callable[[float], list[np.ndarray]]
        Traces the markers at a tolerance, on this resolution's field.
    field : BoozerSplineField
        The exact field the traces are measured on.
    cfg : BenchmarkConfig
        The conservation benchmark's config.
    cell : dict[str, Any]
        ``resolution`` and ``field_build_s``, common to the cells.
    backend : str
        The leg's backend, "cpu" or "metal", which sets the repeats.
    verbose : bool
        Whether this is the rank that measures and files the cells (rank 0
        of an MPI leg); the others only trace and time.

    Returns
    -------
    tuple[list[dict[str, Any]], np.ndarray]
        The cells' records (record_cell, with their timing fields), and
        (len(tolerances), nparticles) per-marker drifts; on the other
        ranks, records of timings only and zero drifts.
    """
    tols = cfg.sweep().tolerances
    n = cfg.sweep().nparticles
    drift = np.zeros((len(tols), n))

    def record(j: int, res_tys: list[np.ndarray]) -> dict[str, Any]:
        if not verbose:
            return {}
        drift[j], rec = record_cell(field, res_tys, cfg, {**cell, "tol": tols[j]})
        return rec

    records = time_in_rounds(
        [f"res {cell['resolution']}, tol {t:g}" for t in tols],
        [repeats(backend, n)] * len(tols),
        lambda j: trace(tols[j]),
        record,
        verbose,
    )
    return records, drift


def record_cell(
    field: BoozerSplineField,
    res_tys: list[np.ndarray],
    cfg: BenchmarkConfig,
    cell: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """A (resolution, tolerance) cell's drifts and its results record.

    Parameters
    ----------
    field : BoozerSplineField
        The exact field the traces are measured on.
    res_tys : list[np.ndarray]
        The cell's traces, rows (t, s, theta, zeta, vpar).
    cfg : BenchmarkConfig
        The conservation benchmark's config.
    cell : dict[str, Any]
        ``resolution``, ``tol`` and ``field_build_s``, to which the record
        adds ``n_lost`` and the ``drift`` summary.

    Returns
    -------
    tuple[np.ndarray, dict[str, Any]]
        (nparticles,) per-marker drift (peta_drift), and the record, which
        is also printed.
    """
    drift = peta_drift(field, res_tys, cfg)
    record = {
        **cell,
        "n_lost": n_lost(res_tys, cfg.tracing.tmax_s),
        "drift": summarise(drift),
    }
    print(
        f"res {record['resolution']}, tol {record['tol']:g}: "
        f"median drift {record['drift']['p50']:.2e}",
        flush=True,
    )
    return drift, record


def summarise(drift: np.ndarray) -> dict[str, float]:
    """Percentiles and maximum of the per-marker drift."""
    stats = {f"p{q}": float(np.percentile(drift, q)) for q in PERCENTILES}
    stats["max"] = float(drift.max())
    return stats


def drift_path(results_path: Path) -> Path:
    """Where the per-marker drifts belonging to a results JSON are stored."""
    return results_path.with_name(f"{results_path.stem}_drift.npz")


def write_results(
    path: Path, results: dict[str, Any], drift: np.ndarray, peta0: np.ndarray
) -> None:
    """Write the summary as JSON and the per-marker data beside it.

    The drifts are stored in float32, ample for an error measure, which
    keeps a run's file under the repository's 500 KB pre-commit limit.

    Parameters
    ----------
    path : Path
        JSON file to write.
    results : dict[str, Any]
        Timings and drift summaries per (resolution, tolerance) cell.
    drift : np.ndarray
        (nresolutions, ntolerances, nparticles) per-marker drift, in the
        config's resolution and tolerance order.
    peta0 : np.ndarray
        (nparticles,) float64 initial p_eta of the markers (initial_peta).
    """
    write_json(path, results)
    np.savez_compressed(drift_path(path), drift=drift.astype(np.float32), peta0=peta0)
