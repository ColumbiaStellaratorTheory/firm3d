"""Shared pieces of the CPU and Metal collisional benchmarks.

Both legs trace the same ensembles in the same order: the scaling ensembles,
timed, then the validation ensemble, whose final states (t, s, theta, zeta,
v_par, v) are filed for the distribution comparison
(tooling/analysis/collision_stats.py).
Only the tracer differs between the legs.
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from tooling import common as bc
from tooling import machine as mach
from tooling.analysis import collision_stats as cs

# (points, vpar, tmax) -> (nparticles, 6) final states (t, s, theta, zeta, vpar, v)
Tracer = Callable[[np.ndarray, np.ndarray, float], np.ndarray]
# nparticles -> the benchmark's first nparticles: (n, 3) positions, (n,) vpar
Sampler = Callable[[int], tuple[np.ndarray, np.ndarray]]


def snap_survivor_times(final: np.ndarray, tmax: float) -> np.ndarray:
    """Final states with survivors' times snapped onto tmax (a copy).

    As tooling.common.snap_survivor_times_inplace, for an array of final
    states rather than per-particle trajectories.
    """
    snapped = final.copy()
    snapped[~bc.lost_mask(snapped[:, 0], tmax), 0] = tmax
    return snapped


def run_workloads(
    cfg: dict[str, Any],
    trace: Tracer,
    sample: Sampler,
    results: dict[str, Any],
    verbose: bool,
) -> np.ndarray:
    """Trace the scaling and validation ensembles, filling ``results``.

    Parameters
    ----------
    cfg : dict[str, Any]
        Parsed benchmark config.
    trace : Tracer
        The leg's tracer.
    sample : Sampler
        The benchmark's ensembles.
    results : dict[str, Any]
        Gains ``scaling`` (wall time and losses per ensemble) and
        ``validation`` (wall time, losses, and the moments of v / v0, pitch,
        and s over confined particles).
    verbose : bool
        Print progress (rank 0 of an MPI leg).

    Returns
    -------
    np.ndarray
        (nparticles, 6) final states of the validation ensemble.
    """
    tmax = float(cfg["tracing"]["tmax_s"])
    job = bc.stopwatch_job(verbose)
    scaling = []
    for n in cfg["scaling_nparticles"]:
        points, vpar = sample(int(n))
        with mach.Stopwatch(job) as clock:
            final = trace(points, vpar, tmax)
        n_lost = int(bc.lost_mask(final[:, 0], tmax).sum())
        scaling.append(
            {"nparticles": int(n), "tmax_s": tmax, **clock.timing, "n_lost": n_lost}
        )
        if verbose:
            print(f"n={n}: {clock.wall_s:.2f} s wall, {n_lost} lost", flush=True)
    results["scaling"] = scaling

    val = cfg["validation"]
    n_val, tmax_val = int(val["nparticles"]), float(val["tmax_s"])
    points, vpar = sample(n_val)
    with mach.Stopwatch(job) as clock:
        final = trace(points, vpar, tmax_val)
    final = snap_survivor_times(final, tmax_val)
    wall = clock.wall_s
    v0 = bc.particle(cfg).velocity
    results["validation"] = {
        "nparticles": n_val,
        "tmax_s": tmax_val,
        **clock.timing,
        "n_lost": int(bc.lost_mask(final[:, 0], tmax_val).sum()),
        "moments": cs.moments(final, tmax_val, v0),
    }
    if verbose:
        m = results["validation"]["moments"]
        print(
            f"validation n={n_val}, tmax={tmax_val:g}: {wall:.2f} s wall, "
            f"{results['validation']['n_lost']} lost, mean v/v0 "
            f"{m['v']['mean']:.5f}",
            flush=True,
        )
    return final
