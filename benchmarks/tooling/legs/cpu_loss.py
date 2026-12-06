"""CPU (MPI) scaling benchmark for FIRM3D tracing.

The CPU counterpart of tooling/legs/metal_loss.py: traces the same fusion-birth
ensembles with the double-precision MPI tracer and writes timings and the
loss-fraction curve to JSON, final states to a sibling .npz (rank 0 only).
Normally launched by run_benchmark.py; by hand, from benchmarks/, one rank
per physical core:

Usage
-----
mpiexec -n 10 python -m mpi4py -m tooling.legs.cpu_loss \
    suite/alpha-loss-wistell-a/config.yaml cpu.json

(-m mpi4py turns an uncaught exception on any rank into MPI_Abort; without it
the surviving ranks deadlock in the next collective.)
"""

import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from mpi4py import MPI  # noqa: F401  (must precede firm3d modules)

from tooling import common as bc
from tooling import config
from firm3d.field.boozermagneticfield import (
    BoozerRadialInterpolant,
    InterpolatedBoozerField,
)
from firm3d.field.tracing import (
    MaxToroidalFluxStoppingCriterion,
    trace_particles_boozer,
    trace_particles_boozer_perturbed,
)
from firm3d.util.mpi import comm_world, verbose


def trace(
    field,
    points: np.ndarray,
    vpar: np.ndarray,
    tmax: float,
    tol: float,
    species: bc.Particle,
    save: dict,
) -> list[np.ndarray]:
    """One CPU trace across the MPI ranks; returns per-particle rows.

    save: the trajectory-saving arguments (tooling.common.save_options).
    """
    res_tys, _ = trace_particles_boozer(
        field,
        points,
        vpar,
        tmax=tmax,
        mass=species.mass,
        charge=species.charge,
        Ekin=species.energy,
        comm=comm_world,
        abstol=tol,
        reltol=tol,
        stopping_criteria=[MaxToroidalFluxStoppingCriterion(1.0)],
        **save,
    )
    return res_tys


Tracer = Callable[[np.ndarray, np.ndarray, float], list[np.ndarray]]


def make_tracer(
    cfg: dict,
    bri: BoozerRadialInterpolant,
    field: InterpolatedBoozerField,
    species: bc.Particle,
    tol: float,
) -> Tracer:
    """The benchmark's CPU trace, (points, vpar, tmax) -> per-particle rows.

    With waves (a config's perturbation), the perturbed tracer in the
    equations of the equilibrium's type, from each particle's magnetic
    moment at its start; otherwise the equilibrium tracer.
    """
    waves = bc.build_waves(cfg, field)
    save = bc.save_options(cfg)
    if waves is None:
        return lambda points, vpar, tmax: trace(
            field, points, vpar, tmax, tol, species, save
        )
    mode = bc.perturbed_mode(bri.field_type)

    def trace_waves(points: np.ndarray, vpar: np.ndarray, tmax: float) -> list:
        mus = bc.magnetic_moments(field, points, vpar, species.velocity)
        res_tys, _ = trace_particles_boozer_perturbed(
            waves,
            points,
            vpar,
            mus,
            tmax=tmax,
            mass=species.mass,
            charge=species.charge,
            Ekin=species.energy,
            comm=comm_world,
            abstol=tol,
            reltol=tol,
            stopping_criteria=[MaxToroidalFluxStoppingCriterion(1.0)],
            mode=mode,
            forget_exact_path=True,
        )
        # The perturbed integrator carries time as a fifth state, which it
        # appends as a sixth column; keep (t, s, theta, zeta, vpar).
        return [ty[:, :5] for ty in res_tys]

    return trace_waves


def main(config_path: Path, out_path: Path) -> None:
    """Run the CPU benchmark and write results from rank 0.

    Parameters
    ----------
    config_path : Path
        Benchmark YAML config.
    out_path : Path
        JSON results file to write.
    """
    cfg = config.load(config_path).raw  # a misspelt key fails here
    species = bc.particle(cfg)
    tol = bc.tracing_tol(cfg, "cpu")

    results: dict = {
        "backend": "cpu",
        "ranks": comm_world.size if comm_world is not None else 1,
        "resolution": int(cfg["interpolation"]["resolution"]),
        "tol": tol,
    }

    t0 = time.time()
    bri, field = bc.build_field(cfg, comm=comm_world)
    results["field_build_s"] = time.time() - t0
    if verbose:
        print(f"equilibrium build: {results['field_build_s']:.1f} s", flush=True)
    tracer = make_tracer(cfg, bri, field, species, tol)

    final = bc.run_loss_workloads(
        cfg,
        tracer,
        lambda n: bc.sample_ensemble(field, n, cfg, species.velocity, comm=comm_world),
        results["backend"],
        results,
        verbose,
    )
    if verbose:
        bc.write_results(out_path, results, final)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
