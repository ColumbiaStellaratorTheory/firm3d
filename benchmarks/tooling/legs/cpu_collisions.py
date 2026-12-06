"""CPU (MPI) collisional benchmark for FIRM3D tracing.

The CPU counterpart of tooling/legs/metal_collisions.py: traces the same
fusion-birth ensembles with Monte Carlo Coulomb collisions, using the
double-precision MPI tracer, and writes timings and final-state moments to
JSON, final states to a sibling .npz (rank 0 only). Normally launched by
run_benchmark.py; by hand, one rank per physical core:

Usage
-----
mpiexec -n 10 python -m mpi4py -m tooling.legs.cpu_collisions \
    suite/upstream-boozer-collisional/config.yaml cpu.json
"""

import sys
import time
from pathlib import Path

import numpy as np
from mpi4py import MPI  # noqa: F401  (must precede firm3d modules)

from tooling import collisions as bcc
from tooling import common as bc
from tooling import config
from firm3d.field.collisions import trace_particles_boozer_with_collisions
from firm3d.field.tracing import MaxToroidalFluxStoppingCriterion
from firm3d.util.mpi import comm_world, verbose


def main(config_path: Path, out_path: Path) -> None:
    """Run the CPU benchmark and write results from rank 0.

    Parameters
    ----------
    config_path : Path
        Benchmark YAML config.
    out_path : Path
        JSON results file to write.
    """
    typed = config.load(config_path)  # a misspelt key fails here
    cfg = typed.raw
    species = bc.particle(cfg)
    tol = bc.tracing_tol(cfg, "cpu")
    rng_seed = int(cfg["tracing"]["rng_seed"])
    backgrounds = bc.Backgrounds.from_config(cfg).thermal_backgrounds()

    results: dict = {
        "backend": "cpu",
        "ranks": comm_world.size if comm_world is not None else 1,
        "resolution": int(cfg["interpolation"]["resolution"]),
        "tol": tol,
    }
    t0 = time.time()
    _, field = bc.build_field(typed, comm=comm_world)
    results["field_build_s"] = time.time() - t0
    if verbose:
        print(f"equilibrium build: {results['field_build_s']:.1f} s", flush=True)

    def trace(points: np.ndarray, vpar: np.ndarray, tmax: float) -> np.ndarray:
        res_tys, _ = trace_particles_boozer_with_collisions(
            field,
            points,
            vpar,
            backgrounds,
            tmax=tmax,
            mass=species.mass,
            charge=species.charge,
            Ekin=species.energy,
            abstol=tol,
            reltol=tol,
            comm=comm_world,
            stopping_criteria=[MaxToroidalFluxStoppingCriterion(1.0)],
            rng_seed=rng_seed,
        )
        # each trace is its start and final rows, (t, s, theta, zeta, vpar, v)
        return np.array([ty[-1, :6] for ty in res_tys])

    def sample(n: int) -> tuple[np.ndarray, np.ndarray]:
        return bc.sample_ensemble(field, n, typed, species.velocity, comm=comm_world)

    final = bcc.run_workloads(
        typed, trace, sample, results["backend"], results, verbose
    )
    if verbose:
        bc.write_results(out_path, results, final)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
