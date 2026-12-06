"""Shared pieces of the CPU and Metal collisional benchmarks.

Both legs trace the same ensembles in the same order: the scaling ensembles,
timed, then the validation ensemble, then the repeats
(tooling.common.trace_workloads). The validation ensemble's final states
(t, s, theta, zeta, v_par, v) are filed for the distribution comparison
(tooling/analysis/collision_stats.py).
Only the tracer differs between the legs.
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from tooling import common as bc
from tooling.analysis import collision_stats as cs
from tooling.config import BenchmarkConfig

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
    cfg: BenchmarkConfig,
    trace: Tracer,
    sample: Sampler,
    backend: str,
    results: dict[str, Any],
    verbose: bool,
) -> np.ndarray:
    """Trace the scaling and validation ensembles, filling ``results``.

    Parameters
    ----------
    cfg : BenchmarkConfig
        The benchmark's config.
    trace : Tracer
        The leg's tracer.
    sample : Sampler
        The benchmark's ensembles.
    backend : str
        The leg's backend, "cpu" or "metal", which sets the repeats
        (tooling.common.trace_workloads).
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
    v0 = cfg.particle.velocity
    finals: list[np.ndarray] = []

    def record(
        final: np.ndarray, n: int, tmax: float, validation: bool
    ) -> dict[str, Any]:
        if not validation:
            lost = int(bc.lost_mask(final[:, 0], tmax).sum())
            if verbose:
                print(f"n={n}: {lost} lost", flush=True)
            return {"n_lost": lost}
        final = snap_survivor_times(final, tmax)
        finals.append(final)
        fields = {
            "n_lost": int(bc.lost_mask(final[:, 0], tmax).sum()),
            "moments": cs.moments(final, tmax, v0),
        }
        if verbose:
            print(
                f"validation n={n}: {fields['n_lost']} lost, mean v/v0 "
                f"{fields['moments']['v']['mean']:.5f}",
                flush=True,
            )
        return fields

    results["scaling"], results["validation"] = bc.trace_workloads(
        cfg, trace, sample, backend, verbose, record
    )
    return finals[0]
